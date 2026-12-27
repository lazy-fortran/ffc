! Expressions of C as a small tree. It exists until the expression is translated by c_output.f90. The procedures here
! apply the rules for types and conversions (N1570, 6.3 and 6.5) and calculate what is constant.
!
! There are no special nodes for variables: an object is n_load of an address, and the address is a value like any other.
module c_tree
  use, intrinsic :: iso_fortran_env, only: int64
  use ir, only: type_bytes, type_is_signed, type_is_real, t_u64, t_f32, t_f64, o_add, o_subtract, o_multiply, o_divide, &
                o_remainder, o_and, o_or, o_xor, o_shift_left, o_shift_right, o_negate, o_equal, o_not_equal, o_less, &
                o_less_equal, o_greater, o_greater_equal
  use c_types, only: types, pointer_to, member, find_member, is_integer, is_arithmetic, is_scalar, is_record, is_pointer, &
                     is_unsigned, promoted, common_type, stack_type, c_void, c_bool, c_i32, c_i64, c_u64, g_void, g_integer, &
                     g_array, g_function
  use c_words, only: p_not, p_complement, p_times, p_divide, p_modulo, p_plus, p_minus, p_left, p_right, p_less, p_greater, &
                     p_less_equal, p_greater_equal, p_equal, p_not_equal, p_and, p_xor, p_either
  use c_tokens, only: stop_with
  use c_numbers, only: sum_of, difference_of, product_of, is_below, quotient_of, shifted_right
  use real_numbers, only: real_of_integer, real_to_single
  implicit none
  private
  public :: c_node, node, node_count, new_node, make_constant, make_load, make_address_of, make_member, make_value, convert, &
            make_unary, make_binary, make_logical, make_choice, make_assignment, make_update, make_pair, is_constant, wrapped, &
            is_object, add_offset
  public :: n_constant, n_local, n_parameter, n_data, n_procedure, n_load, n_bits, n_unary, n_binary, n_both, n_either, &
            n_choice, n_assign, n_update, n_convert, n_pair, n_call

  integer, parameter :: n_constant = 1               ! value, for real numbers its bits
  integer, parameter :: n_local = 2                  ! address in the memory of the procedure + value
  integer, parameter :: n_parameter = 3              ! address of parameter number value
  integer, parameter :: n_data = 4                   ! address of data with a name + value
  integer, parameter :: n_procedure = 5              ! address of a function with a name
  integer, parameter :: n_load = 6                   ! what stands at address a
  integer, parameter :: n_bits = 7                   ! bit-field, value = number of the member, a = address of its unit
  integer, parameter :: n_unary = 8                  ! code = o_negate, or o_xor for ~
  integer, parameter :: n_binary = 9                 ! code, a, b. Both have the same type, except for shifts
  integer, parameter :: n_both = 10, n_either = 11   ! && ||
  integer, parameter :: n_choice = 12                ! a ? b : c
  integer, parameter :: n_assign = 13                ! a = b
  integer, parameter :: n_update = 14                ! a = a code b, calculated with type c. value = 1: the result is the old value
  integer, parameter :: n_convert = 15
  integer, parameter :: n_pair = 16                  ! a, b
  integer, parameter :: n_call = 17                  ! function a, first argument b, the others follow by next

  type :: c_node
    integer :: kind
    integer :: type
    integer :: a, b, c
    integer :: code
    integer :: name
    integer :: next
    integer(int64) :: value
  end type c_node

  integer, parameter :: node_limit = 400000
  type(c_node) :: node(node_limit)
  integer :: node_count

contains

  subroutine new_node(kind, type, a, b, r)
    integer, intent(in) :: kind, type, a, b
    integer, intent(out) :: r
    if (node_count == node_limit) call stop_with('expression too long')
    node_count = node_count + 1
    r = node_count
    node(r)%kind = kind
    node(r)%type = type
    node(r)%a = a
    node(r)%b = b
    node(r)%c = 0
    node(r)%code = 0
    node(r)%name = 0
    node(r)%next = 0
    node(r)%value = 0
  end subroutine new_node

  subroutine make_constant(value, type, r)
    integer(int64), intent(in) :: value
    integer, intent(in) :: type
    integer, intent(out) :: r
    call new_node(n_constant, type, 0, 0, r)
    node(r)%value = value
  end subroutine make_constant

  function is_constant(n) result(r)
    integer, intent(in) :: n
    logical :: r
    r = node(n)%kind == n_constant
  end function is_constant

  function is_object(n) result(r)                    ! an lvalue
    integer, intent(in) :: n
    logical :: r
    r = node(n)%kind == n_load .or. node(n)%kind == n_bits
  end function is_object

  function wrapped(value, type) result(r)            ! an integer as a type of the intermediate representation
    integer(int64), intent(in) :: value
    integer, intent(in) :: type
    integer(int64) :: r, range
    r = value
    if (type_bytes(type) == 8) return
    range = ishft(1_int64, 8*type_bytes(type))
    r = iand(value, range - 1)
    if (type_is_signed(type) .and. r >= range/2) r = r - range
  end function wrapped

  ! ------ Objects and addresses

  subroutine make_load(address, r)
    integer, intent(in) :: address
    integer, intent(out) :: r
    if (.not. is_pointer(node(address)%type)) call stop_with('no pointer')
    call new_node(n_load, types(node(address)%type)%base, address, 0, r)
  end subroutine make_load

  ! The value of an expression: an array becomes the address of its first element, a function its address (6.3.2.1)
  recursive subroutine make_value(n)
    integer, intent(inout) :: n
    integer :: address, type, object
    select case (types(node(n)%type)%group)
    case (g_array)
      if (node(n)%kind /= n_load) call stop_with('array without address')
      address = node(n)%a
      call pointer_to(types(node(n)%type)%base, type)
      call retyped(address, type, n)
    case (g_function)
      n = node(n)%a
    case (g_integer)                                 ! a bit-field that fits into int becomes int (6.3.1.1)
      object = n
      if (node(n)%kind == n_assign .or. node(n)%kind == n_update) object = node(n)%a
      if (node(object)%kind /= n_bits) return
      if (member(int(node(object)%value))%width < 32) call convert(n, c_i32)
    end select
  end subroutine make_value

  subroutine retyped(old, type, n)                   ! the same value with another type of the same size
    integer, intent(in) :: old, type
    integer, intent(out) :: n
    call new_node(0, type, 0, 0, n)
    node(n) = node(old)
    node(n)%type = type
  end subroutine retyped

  subroutine address_of_value(n, address)            ! the value of a struct is its address
    integer, intent(in) :: n
    integer, intent(out) :: address
    integer :: type
    call pointer_to(node(n)%type, type)
    call new_node(n_convert, type, n, 0, address)
  end subroutine address_of_value

  subroutine make_address_of(n)
    integer, intent(inout) :: n
    integer :: type, address
    if (node(n)%kind == n_procedure) return
    if (node(n)%kind == n_bits) call stop_with('address of a bit-field')
    if (node(n)%kind /= n_load) then
      if (.not. is_record(node(n)%type)) call stop_with('address of a value')
      call address_of_value(n, address)
      n = address
      return
    end if
    call pointer_to(node(n)%type, type)
    address = node(n)%a
    call retyped(address, type, n)
  end subroutine make_address_of

  subroutine add_offset(address, offset, type, r)    ! address + bytes, with a new type
    integer, intent(in) :: address, type
    integer(int64), intent(in) :: offset
    integer, intent(out) :: r
    integer :: number
    select case (node(address)%kind)
    case (n_local, n_data, n_constant)
      call retyped(address, type, r)
      node(r)%value = sum_of(node(r)%value, offset)
    case default
      if (offset == 0) then
        call retyped(address, type, r)
        return
      end if
      call make_constant(offset, c_u64, number)
      call new_node(n_binary, type, address, number, r)
      node(r)%code = o_add
      if (node(address)%kind == n_binary) then       ! (x + 8) + 4
        if (node(address)%code == o_add .and. is_constant(node(address)%b)) then
          node(number)%value = sum_of(offset, node(node(address)%b)%value)
          node(r)%a = node(address)%a
        end if
      end if
    end select
  end subroutine add_offset

  subroutine make_member(object, name, r)            ! object.name
    integer, intent(in) :: object, name
    integer, intent(out) :: r
    integer :: m, type, address, place
    integer(int64) :: offset
    if (.not. is_record(node(object)%type)) call stop_with('no struct or union')
    call find_member(node(object)%type, name, m, offset)
    if (m == 0) call stop_with('no such member')
    if (node(object)%kind == n_load) then
      address = node(object)%a
    else
      call address_of_value(object, address)
    end if
    call pointer_to(member(m)%type, type)
    call add_offset(address, offset, type, place)
    call new_node(n_load, member(m)%type, place, 0, r)
    if (member(m)%width > 0) then
      node(r)%kind = n_bits
      node(r)%value = m
    end if
  end subroutine make_member

  ! ------ Conversion

  recursive subroutine convert(n, type)
    integer, intent(inout) :: n
    integer, intent(in) :: type
    integer :: from, to, old, zero
    integer(int64) :: value
    old = n
    if (node(n)%type == type) return
    if (types(type)%group == g_void) then
      call new_node(n_convert, type, old, 0, n)
      return
    end if
    if (is_record(type) .or. is_record(node(n)%type)) then
      call stop_with('a struct or union cannot be converted')
    end if
    if (.not. is_scalar(type) .or. .not. is_scalar(node(n)%type)) call stop_with('no conversion between these types')
    if (type == c_bool) then
      call make_constant(0_int64, node(n)%type, zero)
      call make_binary(p_not_equal, old, zero, n)
      old = n
    end if
    from = stack_type(node(n)%type)
    to = stack_type(type)
    if (is_constant(n)) then
      value = node(n)%value
      if (type_is_real(from) .and. type_is_real(to)) then
        if (to == t_f32 .and. from == t_f64) call real_to_single(node(old)%value, value)
        if (from == t_f64 .or. to == t_f32 .or. value == 0) then
          call make_constant(value, type, n)
          return
        end if
      else if (type_is_real(to)) then
        call real_of_integer(node(old)%value, from == t_u64, value)
        call make_constant(value, type, n)
        if (to == t_f32) call real_to_single(value, node(n)%value)
        return
      else if (.not. type_is_real(from)) then
        call make_constant(wrapped(value, to), type, n)
        return
      end if
    end if
    if (from == to .or. (type_bytes(from) == 8 .and. type_bytes(to) == 8 .and. &
                         .not. type_is_real(from) .and. .not. type_is_real(to))) then
      if (node(old)%kind /= n_load .and. node(old)%kind /= n_bits .and. node(old)%kind /= n_assign .and. &
          node(old)%kind /= n_update .and. node(old)%kind /= n_unary .and. node(old)%kind /= n_binary) then
        call retyped(old, type, n)
        return
      end if
    end if
    call new_node(n_convert, type, old, 0, n)
  end subroutine convert

  ! ------ Operators

  recursive subroutine make_unary(symbol, n)                   ! - ~ ! +
    integer, intent(in) :: symbol
    integer, intent(inout) :: n
    integer :: old, zero, type
    if (symbol == p_not) then
      call make_constant(0_int64, node(n)%type, zero)
      old = n
      call make_binary(p_equal, old, zero, n)
      return
    end if
    if (.not. is_arithmetic(node(n)%type)) call stop_with('no number')
    type = promoted(node(n)%type)
    call convert(n, type)
    if (symbol == p_plus) return
    if (symbol == p_complement .and. .not. is_integer(type)) call stop_with('~ needs an integer')
    if (is_constant(n)) then
      if (symbol == p_complement) then
        node(n)%value = wrapped(-1 - node(n)%value, stack_type(type))
      else if (is_integer(type)) then
        node(n)%value = wrapped(difference_of(0_int64, node(n)%value), stack_type(type))
      else if (stack_type(type) == t_f32) then
        node(n)%value = ieor(node(n)%value, 2147483648_int64)
      else
        node(n)%value = ieor(node(n)%value, ishft(1_int64, 63))
      end if
      return
    end if
    old = n
    call new_node(n_unary, type, old, 0, n)
    node(n)%code = o_negate
    if (symbol == p_complement) node(n)%code = o_xor
  end subroutine make_unary

  function code_of(symbol) result(code)              ! the operation of a symbol
    integer, intent(in) :: symbol
    integer :: code
    select case (symbol)
    case (p_times)
      code = o_multiply
    case (p_divide)
      code = o_divide
    case (p_modulo)
      code = o_remainder
    case (p_plus)
      code = o_add
    case (p_minus)
      code = o_subtract
    case (p_left)
      code = o_shift_left
    case (p_right)
      code = o_shift_right
    case (p_less)
      code = o_less
    case (p_greater)
      code = o_greater
    case (p_less_equal)
      code = o_less_equal
    case (p_greater_equal)
      code = o_greater_equal
    case (p_equal)
      code = o_equal
    case (p_not_equal)
      code = o_not_equal
    case (p_and)
      code = o_and
    case (p_xor)
      code = o_xor
    case default
      code = o_or
    end select
  end function code_of

  recursive subroutine make_binary(symbol, left, right, r)
    integer, intent(in) :: symbol, left, right
    integer, intent(out) :: r
    integer :: a, b, type, code
    logical :: comparison
    a = left
    b = right
    code = code_of(symbol)
    comparison = code >= o_equal .and. code <= o_greater_equal
    if (.not. is_scalar(node(a)%type) .or. .not. is_scalar(node(b)%type)) call stop_with('operator without a number')
    if (is_pointer(node(a)%type) .or. is_pointer(node(b)%type)) then
      if (.not. comparison) then
        call make_pointer_binary(symbol, a, b, r)
        return
      end if
      type = node(a)%type
      if (.not. is_pointer(type)) type = node(b)%type
      call convert(a, type)
      call convert(b, type)
    else if (symbol == p_left .or. symbol == p_right) then
      type = promoted(node(a)%type)
      if (.not. is_integer(type) .or. .not. is_integer(node(b)%type)) call stop_with('shift needs integers')
      call convert(a, type)
      call convert(b, c_i32)
    else
      type = common_type(node(a)%type, node(b)%type)
      if (.not. is_integer(type) .and. (code == o_remainder .or. (code >= o_and .and. code <= o_xor))) &
        call stop_with('operator needs integers')
      call convert(a, type)
      call convert(b, type)
    end if
    if (comparison) type = c_i32
    if (is_constant(a) .and. is_constant(b)) then
      if (.not. type_is_real(stack_type(node(a)%type))) then
        call calculate(code, type, a, b, r)
        if (r > 0) return
      end if
    end if
    call new_node(n_binary, type, a, b, r)
    node(r)%code = code
  end subroutine make_binary

  recursive subroutine make_pointer_binary(symbol, left, right, r)
    integer, intent(in) :: symbol, left, right
    integer, intent(out) :: r
    integer :: a, b, number, size, old
    integer(int64) :: bytes
    a = left
    b = right
    if (.not. is_pointer(node(a)%type)) then
      a = right
      b = left
    end if
    bytes = max(types(types(node(a)%type)%base)%bytes, 1_int64)            ! void and functions count as 1 byte in GNU C
    if (is_pointer(node(b)%type)) then
      if (symbol /= p_minus) call stop_with('two pointers can only be subtracted')
      call convert(a, c_i64)
      call convert(b, c_i64)
      call make_binary(p_minus, a, b, number)
      call make_constant(bytes, c_i64, size)
      call make_binary(p_divide, number, size, r)
      return
    end if
    if (symbol /= p_plus .and. (symbol /= p_minus .or. a == right)) call stop_with('operator not allowed for a pointer')
    call convert(b, c_i64)
    if (is_constant(b)) then
      bytes = product_of(bytes, node(b)%value)
      if (symbol == p_minus) bytes = difference_of(0_int64, bytes)
      call add_offset(a, bytes, node(a)%type, r)
      return
    end if
    if (bytes /= 1) then
      call make_constant(bytes, c_i64, size)
      old = b
      call make_binary(p_times, old, size, b)
    end if
    call new_node(n_binary, node(a)%type, a, b, r)
    node(r)%code = code_of(symbol)
  end subroutine make_pointer_binary

  subroutine calculate(code, type, left, right, r)   ! with two integers. r = 0: division by zero
    integer, intent(in) :: code, type, left, right
    integer, intent(out) :: r
    integer(int64) :: a, b, value
    logical :: unsigned, truth
    a = node(left)%value
    b = node(right)%value
    unsigned = is_unsigned(node(left)%type)
    truth = .false.
    value = 0
    r = 0
    select case (code)
    case (o_add)
      value = sum_of(a, b)
    case (o_subtract)
      value = difference_of(a, b)
    case (o_multiply)
      value = product_of(a, b)
    case (o_divide, o_remainder)
      if (b == 0) return
      value = quotient_of(a, b, unsigned)
      if (code == o_remainder) value = difference_of(a, product_of(value, b))
    case (o_and)
      value = iand(a, b)
    case (o_or)
      value = ior(a, b)
    case (o_xor)
      value = ieor(a, b)
    case (o_shift_left)
      value = ishft(a, int(iand(b, 63_int64)))
    case (o_shift_right)
      value = shifted_right(a, int(iand(b, 63_int64)), unsigned)
    case (o_equal)
      truth = a == b
    case (o_not_equal)
      truth = a /= b
    case (o_less)
      truth = is_below(a, b, unsigned)
    case (o_less_equal)
      truth = .not. is_below(b, a, unsigned)
    case (o_greater)
      truth = is_below(b, a, unsigned)
    case default
      truth = .not. is_below(a, b, unsigned)
    end select
    if (truth) value = 1
    call make_constant(wrapped(value, stack_type(type)), type, r)
  end subroutine calculate

  subroutine make_logical(symbol, a, b, r)           ! && ||
    integer, intent(in) :: symbol, a, b
    integer, intent(out) :: r
    integer :: zero
    logical :: truth
    if (.not. is_scalar(node(a)%type) .or. .not. is_scalar(node(b)%type)) call stop_with('condition without a number')
    if (is_constant(a)) then
      truth = node(a)%value /= 0
      if (truth .eqv. (symbol == p_either)) then     ! the second one does not count
        call make_constant(0_int64, c_i32, r)
        if (truth) node(r)%value = 1
      else
        call make_constant(0_int64, node(b)%type, zero)
        call make_binary(p_not_equal, b, zero, r)
      end if
      return
    end if
    call new_node(n_both, c_i32, a, b, r)
    if (symbol == p_either) node(r)%kind = n_either
  end subroutine make_logical

  subroutine make_choice(condition, yes, no, r)      ! 6.5.15
    integer, intent(in) :: condition, yes, no
    integer, intent(out) :: r
    integer :: type, a, b
    a = yes
    b = no
    type = node(a)%type
    if (types(type)%group == g_void .or. types(node(b)%type)%group == g_void) then
      type = c_void
      call convert(a, type)
      call convert(b, type)
    else if (is_record(type)) then
      if (node(b)%type /= type) call stop_with('different types behind ?')
    else
      if (is_arithmetic(type) .and. is_arithmetic(node(b)%type)) then
        type = common_type(type, node(b)%type)
      else if (.not. is_pointer(type)) then
        type = node(b)%type
      else if (is_pointer(node(b)%type)) then        ! with a null pointer or void *, the other type counts
        if (is_constant(a) .and. types(types(type)%base)%group == g_void) type = node(b)%type
        if (.not. is_constant(b) .and. types(types(node(b)%type)%base)%group == g_void) type = node(b)%type
      end if
      call convert(a, type)
      call convert(b, type)
    end if
    if (is_constant(condition)) then
      r = a
      if (node(condition)%value == 0) r = b
      return
    end if
    call new_node(n_choice, type, condition, a, r)
    node(r)%c = b
  end subroutine make_choice

  subroutine make_assignment(object, value, r)
    integer, intent(in) :: object, value
    integer, intent(out) :: r
    integer :: b
    if (.not. is_object(object)) call stop_with('assignment to a value')
    b = value
    if (is_record(node(object)%type)) then
      if (node(b)%type /= node(object)%type) call stop_with('assignment of another type')
    else
      call convert(b, node(object)%type)
    end if
    call new_node(n_assign, node(object)%type, object, b, r)
  end subroutine make_assignment

  subroutine make_update(symbol, object, value, old_value, r)      ! object symbol= value, ++ and --
    integer, intent(in) :: symbol, object, value
    logical, intent(in) :: old_value
    integer, intent(out) :: r
    integer :: b, type, size, old
    if (.not. is_object(object)) call stop_with('assignment to a value')
    if (.not. is_scalar(node(object)%type) .or. .not. is_scalar(node(value)%type)) call stop_with('operator without a number')
    b = value
    if (is_pointer(node(object)%type)) then
      if (symbol /= p_plus .and. symbol /= p_minus) call stop_with('operator not allowed for a pointer')
      type = c_u64
      call convert(b, c_i64)
      call make_constant(max(types(types(node(object)%type)%base)%bytes, 1_int64), c_i64, size)
      old = b
      call make_binary(p_times, old, size, b)
    else if (symbol == p_left .or. symbol == p_right) then
      type = promoted(node(object)%type)
      call convert(b, c_i32)
    else
      type = common_type(node(object)%type, node(b)%type)
      call convert(b, type)
    end if
    call new_node(n_update, node(object)%type, object, b, r)
    node(r)%code = code_of(symbol)
    node(r)%c = type
    if (old_value) node(r)%value = 1
  end subroutine make_update

  subroutine make_pair(a, b, r)                      ! a, b
    integer, intent(in) :: a, b
    integer, intent(out) :: r
    call new_node(n_pair, node(b)%type, a, b, r)
  end subroutine make_pair

end module c_tree
