! Values, addresses and calls of a Fortran program as operations. Every procedure here leaves what it is named after on the stack.
!
! A text is its address and its length. An array is an address: of the first element if it has a fixed size and is no argument,
! otherwise of its descriptor. The arrays of Core have no gaps, so the distance between two elements is the size of one.
module fortran_values
  use, intrinsic :: iso_fortran_env, only: int64
  use fortran_tokens, only: spelling
  use names, only: enter_text
  use messages, only: reject
  use tree, only: node, e_name, e_literal, e_unary, e_binary, e_member, e_empty, e_parentheses, e_element, e_part, e_substring, &
                  e_call, e_intrinsic
  use expressions, only: op_multiply, op_divide, op_add, op_subtract, op_equal, op_less, op_less_equal, op_greater, &
                         op_greater_equal, op_and, op_or, op_equivalent
  use symbols, only: symbol, types, scope, entry, b_integer, b_logical, b_character, s_constant
  use intrinsics, only: i_iand, i_ior, i_ieor, i_ishft, i_mod, i_min, i_max, i_abs, i_int, i_ichar, i_achar, i_index, i_len, &
                        i_len_trim, i_size, i_allocated
  use constant_values, only: find_value
  use array_sizes, only: part
  use ir, only: t_none, t_i32, t_i64, t_u8, t_u64, type_bytes, o_constant, o_address, o_local, o_parameter, o_load, o_store, &
                o_add, o_subtract, o_multiply, o_divide, o_remainder, o_and, o_or, o_xor, o_shift_left, o_shift_right, o_negate, &
                o_equal, o_not_equal, o_less, o_less_equal, o_greater, o_greater_equal, o_convert, o_call, o_if, o_else, o_end
  use ir_writer, only: add, add_plain, add_number, reserve_local, load_local
  use assembly_calls, only: note_call
  use fortran_layout, only: bytes_of, ir_type, is_by_value, parameter_count, write_literal, d_address, d_origin, d_lower, &
                            d_extent, d_stride, descriptor_bytes
  implicit none
  private
  public :: open_values, write_value, write_as, write_address, write_text, write_text_address, write_character, write_length, &
            write_call, is_descriptor, is_one_character, load_descriptor, n_assign, n_compare, n_fail, n_allocate, &
            n_free, n_stop, n_start, n_memory

  ! Procedures of fortrt, of library/memory.a2 and of program_start.a2
  integer :: n_assign, n_compare, n_find, n_trimmed, n_fail, n_allocate, n_free, n_read_byte, n_write_byte, &
             n_write_error_byte, n_stop, n_start, n_memory
  integer :: w_get_byte, w_put_byte, w_put_error_byte

contains

  subroutine open_values()                           ! before the tokens are read
    call enter_text(spelling, 'fortrt_strings.assign', n_assign)
    call enter_text(spelling, 'fortrt_strings.compare', n_compare)
    call enter_text(spelling, 'fortrt_strings.find', n_find)
    call enter_text(spelling, 'fortrt_strings.trimmed', n_trimmed)
    call enter_text(spelling, 'fortrt_stop.fail', n_fail)
    call enter_text(spelling, 'allocate_memory', n_allocate)
    call enter_text(spelling, 'free_memory', n_free)
    call enter_text(spelling, 'read_byte', n_read_byte)
    call enter_text(spelling, 'write_byte', n_write_byte)
    call enter_text(spelling, 'write_error_byte', n_write_error_byte)
    call enter_text(spelling, 'stop_program', n_stop)
    call enter_text(spelling, 'start', n_start)
    call enter_text(spelling, 'ffc_memory', n_memory)
    call enter_text(spelling, 'get_byte', w_get_byte)
    call enter_text(spelling, 'put_byte', w_put_byte)
    call enter_text(spelling, 'put_error_byte', w_put_error_byte)
  end subroutine open_values

  ! ------ Integer and logical values

  recursive subroutine write_as(n, type)             ! as a value of this type of the output
    integer, intent(in) :: n, type
    integer(int64) :: value
    logical :: is_known
    if (types(node(n)%type)%base == b_integer) then
      call find_value(n, value, is_known)
      if (is_known) then
        call add(o_constant, type, 0, value)
        return
      end if
    end if
    call write_value(n)
    call convert(ir_type(node(n)%type), type)
  end subroutine write_as

  subroutine convert(from, to)
    integer, intent(in) :: from, to
    if (from /= to) call add(o_convert, to, from, 0_int64)
  end subroutine convert

  recursive subroutine write_value(n)
    integer, intent(in) :: n
    integer(int64) :: value
    logical :: is_known
    integer :: type
    type = ir_type(node(n)%type)
    select case (node(n)%kind)
    case (e_literal)
      call find_value(n, value, is_known)
      call add(o_constant, type, 0, value)
    case (e_name, e_member, e_element)
      if (is_constant(n)) then
        call add(o_constant, type, 0, symbol(node(n)%symbol)%value)
      else
        call write_address(n)
        call add_plain(o_load, type)
      end if
    case (e_parentheses)
      call write_value(node(n)%child)
    case (e_unary)
      call write_value(node(n)%child)
      if (types(node(n)%type)%base == b_logical) then
        call add_number(o_xor, type, 1_int64)
      else if (node(n)%symbol == op_subtract) then
        call add_plain(o_negate, type)
      end if
    case (e_binary)
      call write_binary(n, type)
    case (e_call)
      call write_call(n)
    case (e_intrinsic)
      call write_intrinsic(n, node(n)%symbol, part(n, 2), type)
    case default
      call reject(node(n)%token, 'not supported here')
    end select
  end subroutine write_value

  function is_constant(n) result(answer)             ! the name of one
    integer, intent(in) :: n
    logical :: answer
    answer = .false.
    if (node(n)%kind == e_name) answer = symbol(node(n)%symbol)%kind == s_constant
  end function is_constant

  recursive subroutine write_binary(n, type)
    integer, intent(in) :: n, type
    integer :: a, b, wide
    a = node(n)%child
    b = node(a)%next
    select case (node(n)%symbol)
    case (op_and, op_or)                             ! the second one only if it matters
      call write_value(a)
      call add_plain(o_if, t_i32)
      if (node(n)%symbol == op_or) then
        call add(o_constant, t_i32, 0, 1_int64)
        call add_plain(o_else, t_none)
      end if
      call write_value(b)
      if (node(n)%symbol == op_and) then
        call add_plain(o_else, t_none)
        call add(o_constant, t_i32, 0, 0_int64)
      end if
      call add_plain(o_end, t_none)
    case (op_add, op_subtract, op_multiply, op_divide)
      call write_as(a, type)
      call write_as(b, type)
      if (node(n)%symbol == op_add) call add_plain(o_add, type)
      if (node(n)%symbol == op_subtract) call add_plain(o_subtract, type)
      if (node(n)%symbol == op_multiply) call add_plain(o_multiply, type)
      if (node(n)%symbol == op_divide) call add_plain(o_divide, type)
    case default
      if (types(node(a)%type)%base == b_character) then
        call write_comparison_of_texts(a, b, comparison(node(n)%symbol))
        return
      end if
      wide = ir_type(node(a)%type)
      if (type_bytes(ir_type(node(b)%type)) > type_bytes(wide)) wide = ir_type(node(b)%type)
      call write_as(a, wide)
      call write_as(b, wide)
      call add_plain(comparison(node(n)%symbol), wide)
    end select
  end subroutine write_binary

  function comparison(op) result(operation)
    integer, intent(in) :: op
    integer :: operation
    select case (op)
    case (op_equal, op_equivalent)
      operation = o_equal
    case (op_less)
      operation = o_less
    case (op_less_equal)
      operation = o_less_equal
    case (op_greater)
      operation = o_greater
    case (op_greater_equal)
      operation = o_greater_equal
    case default
      operation = o_not_equal
    end select
  end function comparison

  recursive subroutine write_comparison_of_texts(a, b, operation)
    integer, intent(in) :: a, b, operation
    if (is_one_character(a) .and. is_one_character(b)) then
      call write_character(a)
      call write_character(b)
      call add_plain(operation, t_u8)
    else
      call write_text(b)
      call write_text(a)
      call add(o_call, t_i32, n_compare, 4_int64)
      call add_number(operation, t_i32, 0_int64)
    end if
  end subroutine write_comparison_of_texts

  ! ------ Addresses

  function is_descriptor(s) result(answer)           ! an array that is found through a descriptor
    integer, intent(in) :: s
    logical :: answer
    answer = symbol(s)%is_allocatable .or. symbol(s)%argument > 0 .and. symbol(s)%rank > 0
  end function is_descriptor

  subroutine write_symbol_address(s)
    integer, intent(in) :: s
    if (symbol(s)%argument > 0) then
      call add(o_parameter, t_none, 0, symbol(s)%place + parameter_count(s) - 1)
      if (.not. is_by_value(s)) call add_plain(o_load, t_u64)
    else if (symbol(s)%is_saved .or. symbol(s)%kind == s_constant) then
      call add(o_address, t_none, int(symbol(s)%place), 0_int64)
    else
      call add(o_local, t_none, 0, symbol(s)%place)
    end if
  end subroutine write_symbol_address

  recursive subroutine write_address(n)              ! of a variable, constant or part of one
    integer, intent(in) :: n
    select case (node(n)%kind)
    case (e_name)
      call write_symbol_address(node(n)%symbol)
    case (e_member)
      call write_address(node(n)%child)
      call add_offset(symbol(node(n)%symbol)%place)
    case (e_element)
      call write_element(node(n)%child, node(node(n)%child)%next)
    case (e_parentheses)
      call write_address(node(n)%child)
    case default
      call reject(node(n)%token, 'not supported here')
    end select
  end subroutine write_address

  subroutine add_offset(bytes)                       ! to an address
    integer(int64), intent(in) :: bytes
    if (bytes /= 0) call add_number(o_add, t_u64, bytes)
  end subroutine add_offset

  subroutine load_descriptor(bytes, type)            ! the address of the descriptor stands on the stack
    integer, intent(in) :: bytes, type
    call add_offset(int(bytes, int64))
    call add_plain(o_load, type)
  end subroutine load_descriptor

  recursive subroutine write_element(array, index)   ! its address. index = 0: of the first element
    integer, intent(in) :: array, index
    integer(int64) :: bytes, value
    logical :: is_known
    integer :: s
    s = node(array)%symbol
    call find_element_bytes(array, bytes)
    call write_address(array)
    if (is_descriptor(s)) then
      if (index == 0) call load_descriptor(d_address, t_u64)
      if (index > 0) call load_descriptor(d_origin, t_u64)
    end if
    if (index == 0) return
    call find_value(index, value, is_known)
    if (.not. is_known) then
      value = 0
      call write_as(index, t_i64)
      if (bytes /= 1) call add_number(o_multiply, t_i64, bytes)
      call convert(t_i64, t_u64)
      call add_plain(o_add, t_u64)
    end if
    if (.not. is_descriptor(s)) value = value - symbol(s)%lower
    call add_offset(value*bytes)
  end subroutine write_element

  subroutine find_element_bytes(array, bytes)
    integer, intent(in) :: array
    integer(int64), intent(out) :: bytes
    bytes = bytes_of(node(array)%type)
    if (bytes < 0) call reject(node(array)%token, 'arrays of texts of unknown length not supported')
  end subroutine find_element_bytes

  ! ------ Arrays as arguments

  recursive subroutine write_array(n)                ! the address of a descriptor whose first index is 1
    integer, intent(in) :: n
    integer(int64) :: place, bytes
    integer :: array, first, last
    array = n
    first = 0
    last = 0
    if (node(n)%kind == e_part) then
      array = node(n)%child
      first = part(node(array)%next, 1)
      last = part(node(array)%next, 2)
      if (node(first)%kind == e_empty) first = 0
      if (node(last)%kind == e_empty) last = 0
    else if (node(n)%kind /= e_name .and. node(n)%kind /= e_member) then
      call reject(node(n)%token, 'array not supported here')
    end if
    if (first == 0 .and. last == 0) then
      if (is_descriptor(node(array)%symbol)) then
        call write_address(array)
        return
      end if
    end if
    call find_element_bytes(array, bytes)
    call reserve_local(int(descriptor_bytes, int64), 8, place)
    call add(o_local, t_none, 0, place + d_address)
    call write_element(array, first)
    call add_plain(o_store, t_u64)
    call add(o_local, t_none, 0, place + d_origin)
    call load_local(place + d_address, t_u64)
    call add_number(o_subtract, t_u64, bytes)
    call add_plain(o_store, t_u64)
    call store_number(place + d_lower, 1_int64)
    call store_number(place + d_stride, bytes)
    call write_extent(array, first, last, place + d_extent)
    call add(o_local, t_none, 0, place)
  end subroutine write_array

  subroutine store_number(place, value)
    integer(int64), intent(in) :: place, value
    call add(o_local, t_none, 0, place)
    call add(o_constant, t_i64, 0, value)
    call add_plain(o_store, t_i64)
  end subroutine store_number

  recursive subroutine write_extent(array, first, last, place)
    integer, intent(in) :: array, first, last
    integer(int64), intent(in) :: place
    integer :: s
    s = node(array)%symbol
    call add(o_local, t_none, 0, place)
    if (last > 0) then
      call write_as(last, t_i64)
    else if (is_descriptor(s)) then
      call write_address(array)
      call load_descriptor(d_extent, t_i64)
    else
      call add(o_constant, t_i64, 0, symbol(s)%lower + symbol(s)%elements - 1)
    end if
    if (first > 0) then
      call write_as(first, t_i64)
    else if (is_descriptor(s)) then
      call add(o_constant, t_i64, 0, 1_int64)
    else
      call add(o_constant, t_i64, 0, symbol(s)%lower)
    end if
    call add_plain(o_subtract, t_i64)
    call add_number(o_add, t_i64, 1_int64)
    call add_plain(o_store, t_i64)
    call load_local(place, t_i64)                    ! no element instead of a negative number
    call add_number(o_less, t_i64, 0_int64)
    call add_plain(o_if, t_none)
    call store_number(place, 0_int64)
    call add_plain(o_end, t_none)
  end subroutine write_extent

  ! ------ Texts

  function is_one_character(n) result(answer)
    integer, intent(in) :: n
    logical :: answer
    answer = types(node(n)%type)%length == 1
  end function is_one_character

  recursive subroutine write_character(n)            ! the value of a text of length 1
    integer, intent(in) :: n
    if (node(n)%kind == e_intrinsic .and. node(n)%symbol == i_achar) then
      call write_as(part(n, 2), t_u8)
    else
      call write_text_address(n)
      call add_plain(o_load, t_u8)
    end if
  end subroutine write_character

  recursive subroutine write_text(n)
    integer, intent(in) :: n
    call write_text_address(n)
    call write_length(n)
  end subroutine write_text

  recursive subroutine write_text_address(n)
    integer, intent(in) :: n
    integer :: name, first
    integer(int64) :: place
    select case (node(n)%kind)
    case (e_literal)
      call write_literal(n, name)
      call add(o_address, t_none, name, 0_int64)
    case (e_parentheses)
      call write_text_address(node(n)%child)
    case (e_substring)
      call write_text_address(node(n)%child)
      first = part(node(node(n)%child)%next, 1)
      if (node(first)%kind == e_empty) return
      call write_as(first, t_i64)
      call add_number(o_subtract, t_i64, 1_int64)
      call convert(t_i64, t_u64)
      call add_plain(o_add, t_u64)
    case (e_intrinsic)                               ! achar is the only one
      call reserve_local(8_int64, 8, place)
      call add(o_local, t_none, 0, place)
      call write_character(n)
      call add_plain(o_store, t_u8)
      call add(o_local, t_none, 0, place)
    case default
      call write_address(n)
    end select
  end subroutine write_text_address

  recursive subroutine write_length(n)               ! i32
    integer, intent(in) :: n
    integer :: first, last
    integer(int64) :: place
    if (types(node(n)%type)%length >= 0) then
      call add(o_constant, t_i32, 0, int(types(node(n)%type)%length, int64))
      return
    end if
    select case (node(n)%kind)
    case (e_name)                                    ! an argument
      call add(o_parameter, t_none, 0, symbol(node(n)%symbol)%place)
      call add_plain(o_load, t_i32)
    case (e_parentheses)
      call write_length(node(n)%child)
    case (e_substring)
      first = part(node(node(n)%child)%next, 1)
      last = part(node(node(n)%child)%next, 2)
      call reserve_local(8_int64, 8, place)
      call add(o_local, t_none, 0, place)
      if (node(last)%kind == e_empty) call write_length(node(n)%child)
      if (node(last)%kind /= e_empty) call write_as(last, t_i32)
      if (node(first)%kind /= e_empty) then
        call write_as(first, t_i32)
        call add_plain(o_subtract, t_i32)
        call add_number(o_add, t_i32, 1_int64)
      end if
      call add_plain(o_store, t_i32)
      call load_local(place, t_i32)
      call add_number(o_less, t_i32, 0_int64)
      call add_plain(o_if, t_i32)
      call add(o_constant, t_i32, 0, 0_int64)
      call add_plain(o_else, t_none)
      call load_local(place, t_i32)
      call add_plain(o_end, t_none)
    case default
      call reject(node(n)%token, 'length not supported here')
    end select
  end subroutine write_length

  ! ------ Calls

  recursive subroutine write_call(n)                 ! without a value for a subroutine
    integer, intent(in) :: n
    integer :: s, count, type, first
    s = node(n)%symbol
    first = node(node(n)%child)%next
    type = t_none
    if (node(n)%type > 0) type = ir_type(node(n)%type)
    if (symbol(s)%is_external .and. is_system_call(symbol(s)%name)) then
      call write_system_call(symbol(s)%name, first)
      return
    end if
    count = 0
    if (symbol(s)%arguments >= 0) then
      if (first > 0) call write_arguments(first, scope(symbol(s)%inner)%first, count)
    else
      call write_references(first, count)
    end if
    call note_call(s, count)
    call add(o_call, type, int(symbol(s)%place), int(count, int64))
  end subroutine write_call

  function is_system_call(name) result(answer)
    integer, intent(in) :: name
    logical :: answer
    answer = name == w_get_byte .or. name == w_put_byte .or. name == w_put_error_byte
  end function is_system_call

  recursive subroutine write_system_call(name, a)    ! the three procedures that every program of the chain can use
    integer, intent(in) :: name, a
    integer :: type
    if (a == 0) return
    type = ir_type(node(a)%type)
    if (name == w_get_byte) then
      call write_address(a)
      call add(o_call, t_i64, n_read_byte, 0_int64)
      call convert(t_i64, type)
      call add_plain(o_store, type)
      return
    end if
    call write_as(a, t_i64)
    if (name == w_put_byte) call add(o_call, t_none, n_write_byte, 1_int64)
    if (name == w_put_error_byte) call add(o_call, t_none, n_write_error_byte, 1_int64)
  end subroutine write_system_call

  recursive subroutine write_arguments(actual, e, count)         ! the last one first
    integer, intent(in) :: actual, e
    integer, intent(inout) :: count
    integer :: s
    s = entry(e)%symbol
    if (node(actual)%next > 0) call write_arguments(node(actual)%next, entry(e)%next, count)
    if (symbol(s)%rank > 0) then
      if (symbol(s)%is_allocatable) call write_address(actual)
      if (.not. symbol(s)%is_allocatable) call write_array(actual)
    else if (types(symbol(s)%type)%base == b_character) then
      call write_text(actual)
      count = count + 1
    else if (is_by_value(s)) then
      call write_value(actual)
    else
      call write_reference(actual)
    end if
    count = count + 1
  end subroutine write_arguments

  recursive subroutine write_references(actual, count)
    integer, intent(in) :: actual
    integer, intent(inout) :: count
    if (actual == 0) return
    call write_references(node(actual)%next, count)
    call write_reference(actual)
    count = count + 1
  end subroutine write_references

  recursive subroutine write_reference(n)            ! an address, for an expression that of a copy
    integer, intent(in) :: n
    integer(int64) :: place
    logical :: has_address
    has_address = node(n)%kind == e_member .or. node(n)%kind == e_element
    if (node(n)%kind == e_name) has_address = .not. is_constant(n)
    if (has_address) then
      call write_address(n)
      return
    end if
    call reserve_local(8_int64, 8, place)
    call add(o_local, t_none, 0, place)
    call write_value(n)
    call add_plain(o_store, ir_type(node(n)%type))
    call add(o_local, t_none, 0, place)
  end subroutine write_reference

  ! ------ Intrinsic procedures

  recursive subroutine write_intrinsic(n, number, a, type)       ! a = first argument
    integer, intent(in) :: n, number, a, type
    integer(int64) :: value
    logical :: is_known
    select case (number)
    case (i_iand)
      call write_two(a, type, o_and)
    case (i_ior)
      call write_two(a, type, o_or)
    case (i_ieor)
      call write_two(a, type, o_xor)
    case (i_mod)
      call write_two(a, type, o_remainder)
    case (i_min)
      call write_smallest(a, type, o_less)
    case (i_max)
      call write_smallest(a, type, o_greater)
    case (i_abs)
      call write_absolute(a, type)
    case (i_ishft)
      call write_shift(a, type)
    case (i_int)
      call write_as(a, type)
    case (i_ichar)
      call write_character(a)
      call convert(t_u8, type)
    case (i_len)
      call write_length(a)
    case (i_index)
      call write_text(node(a)%next)
      call write_text(a)
      call add(o_call, type, n_find, 4_int64)
    case (i_len_trim)
      call write_text(a)
      call add(o_call, type, n_trimmed, 2_int64)
    case (i_allocated)
      call write_address(a)
      call load_descriptor(d_address, t_u64)
      call add_number(o_not_equal, t_u64, 0_int64)
    case (i_size)
      call find_value(n, value, is_known)
      if (is_known) then
        call add(o_constant, type, 0, value)
      else
        call write_array(a)
        call load_descriptor(d_extent, t_i64)
        call convert(t_i64, type)
      end if
    case default
      call reject(node(n)%token, 'not supported here')
    end select
  end subroutine write_intrinsic

  recursive subroutine write_two(a, type, operation)
    integer, intent(in) :: a, type, operation
    call write_as(a, type)
    call write_as(node(a)%next, type)
    call add_plain(operation, type)
  end subroutine write_two

  recursive subroutine write_smallest(a, type, operation)        ! for greater: the largest
    integer, intent(in) :: a, type, operation
    integer(int64) :: best, next
    integer :: n
    call reserve_local(8_int64, 8, best)
    call reserve_local(8_int64, 8, next)
    call add(o_local, t_none, 0, best)
    call write_as(a, type)
    call add_plain(o_store, type)
    n = node(a)%next
    do while (n > 0)
      call add(o_local, t_none, 0, next)
      call write_as(n, type)
      call add_plain(o_store, type)
      call load_local(next, type)
      call load_local(best, type)
      call add_plain(operation, type)
      call add_plain(o_if, t_none)
      call add(o_local, t_none, 0, best)
      call load_local(next, type)
      call add_plain(o_store, type)
      call add_plain(o_end, t_none)
      n = node(n)%next
    end do
    call load_local(best, type)
  end subroutine write_smallest

  recursive subroutine write_absolute(a, type)
    integer, intent(in) :: a, type
    integer(int64) :: place
    call reserve_local(8_int64, 8, place)
    call add(o_local, t_none, 0, place)
    call write_as(a, type)
    call add_plain(o_store, type)
    call load_local(place, type)
    call add_number(o_less, type, 0_int64)
    call add_plain(o_if, type)
    call load_local(place, type)
    call add_plain(o_negate, type)
    call add_plain(o_else, t_none)
    call load_local(place, type)
    call add_plain(o_end, t_none)
  end subroutine write_absolute

  recursive subroutine write_shift(a, type)          ! ishft: negative numbers to the right. 0 if all bits are gone
    integer, intent(in) :: a, type
    integer(int64) :: value, place, count, bits
    logical :: is_known
    bits = 8*type_bytes(type)
    call find_value(node(a)%next, value, is_known)
    if (is_known) then
      if (abs(value) >= bits) then
        call add(o_constant, type, 0, 0_int64)
        return
      end if
      call write_as(a, type)
      if (value > 0) then
        call add(o_constant, t_i32, 0, value)
        call add_plain(o_shift_left, type)
      else if (value < 0) then
        call shift_right(type, value, 0_int64)
      end if
      return
    end if
    call reserve_local(8_int64, 8, place)
    call reserve_local(8_int64, 8, count)
    call add(o_local, t_none, 0, place)
    call write_as(a, type)
    call add_plain(o_store, type)
    call add(o_local, t_none, 0, count)
    call write_as(node(a)%next, t_i32)
    call add_plain(o_store, t_i32)
    call load_local(count, t_i32)
    call add_number(o_less, t_i32, 0_int64)
    call add_plain(o_if, type)
    call load_local(count, t_i32)
    call add_number(o_less_equal, t_i32, -bits)
    call add_plain(o_if, type)
    call add(o_constant, type, 0, 0_int64)
    call add_plain(o_else, t_none)
    call load_local(place, type)
    call shift_right(type, 0_int64, count)
    call add_plain(o_end, t_none)
    call add_plain(o_else, t_none)
    call load_local(count, t_i32)
    call add_number(o_greater_equal, t_i32, bits)
    call add_plain(o_if, type)
    call add(o_constant, type, 0, 0_int64)
    call add_plain(o_else, t_none)
    call load_local(place, type)
    call load_local(count, t_i32)
    call add_plain(o_shift_left, type)
    call add_plain(o_end, t_none)
    call add_plain(o_end, t_none)
  end subroutine write_shift

  subroutine shift_right(type, value, place)         ! by -value, or if that is 0 by the negative of a local variable
    integer, intent(in) :: type
    integer(int64), intent(in) :: value, place
    integer :: unsigned
    unsigned = type + t_u64 - t_i64
    call convert(type, unsigned)
    if (value /= 0) then
      call add(o_constant, t_i32, 0, -value)
    else
      call load_local(place, t_i32)
      call add_plain(o_negate, t_i32)
    end if
    call add_plain(o_shift_right, unsigned)
    call convert(unsigned, type)
  end subroutine shift_right

end module fortran_values
