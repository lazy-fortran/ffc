! Where Fortran objects stand in memory: sizes, places of components, names in the output and initial values.
!
! symbol%place is the size of a derived type, the distance of a component from the beginning of its type, and the name in the output
! of a procedure or of data. Where a variable of a procedure stands is in object, set by fortran_output.
module fortran_layout
  use, intrinsic :: iso_fortran_env, only: int64
  use buffers, only: buffer, open_buffer, put_text, put_byte_to, put_decimal
  use names, only: enter_name, put_name
  use expression_types, only: is_pattern
  use references, only: find_component, n_assignment
  use array_sizes, only: find_bounds_of
  use fortran_tokens, only: spelling, token, source_text, statement_of, skip_continuation
  use messages, only: makes_objects, rule_elsewhere, need_standard, need_extension
  use messages, only: reject, is_linked, has_old_formats, has_escapes, has_rule, rule_unset, &
                      unset_integer, unset_real, unset_logical, &
                      unset_text, fills_integers, fills_types
  use format_rules, only: check_format, found, form_width, form_exponent, form_empty, form_count, form_comma, form_dollar, &
                          form_hollerith, form_defined, form_mode, form_general, form_general_exponent, form_general_digits, &
                          form_real, form_logical, form_text
  use a2_lines, only: is_library
  use old_structures, only: marks, mark_kind, mark_token, mark_owner, m_union, m_map, m_end_map, m_end_union
  use stored_library, only: is_left_out
  use tree, only: node, nodes, e_literal, e_constructor, e_unary, e_binary, e_parentheses, e_complex, e_implied_do, e_typed, &
                  e_name, e_named, e_structure, e_element, e_substring, e_member, e_intrinsic, e_empty
  use array_sizes, only: part
  use intrinsics, only: i_achar, i_char, i_real, i_reshape
  use expressions, only: op_add, op_subtract, op_multiply, op_divide, op_power, op_join
  use rule_numbers, only: r_language_binding_spec, r_data_stmt_object, r_explicit_shape_spec, r_lower_bound, &
                          r_assumed_implied_spec
  use fortran_tokens, only: k_text, k_hollerith, k_boz, k_format
  use symbols, only: global_scope, is_unsigned, base_of, symbol, symbols_used, types, scope, entry, specific, find_outward, &
               b_integer, b_logical, &
               b_character, &
               b_derived, b_real, b_typeless, &
                     b_complex, b_any, b_nothing, s_type, s_constant, s_variable, s_subroutine, s_function, s_module, &
                     s_component, s_program, s_generic, intent_in, a_explicit, a_assumed_size, is_procedure_kind
  use constant_values, only: find_number_behind
  use constant_values, only: filled_length, find_character, find_number, find_known_number
  use constant_values, only: find_value, next_character, get_long_bits, read_escape
  use expression_types, only: list_components
  use real_numbers, only: read_decimal, real_to_single
  use wide_numbers, only: wide_number, read_wide, integer_of_number
  use exact_numbers, only: exact_number
  use real_functions, only: pack_number
  use ir, only: type_is_signed, type_is_real, t_u64, t_i8, t_i16, t_i32, t_i64, t_f32, t_f64, t_f16, t_x10, t_x16, t_i128, &
               o_address, o_procedure_address, o_add, o_subtract, o_multiply, o_divide
  use data_image, only: open_image, put_byte_in_image, put_address_in_image, write_image, keep_image, is_zero_in_image, &
                        repeat_in_image
  implicit none
  private
  public :: unsigned_of, signed_of

  logical, public :: without_final = .false.         ! the variables that end now are not finalized
  public :: has_assigned_part, has_pointer_part, &
            lay_out_types, name_symbols, open_objects, bytes_of, ir_type, variable_bytes, is_value_type, &
               is_wide, is_internal, &
            find_unset, passing_of, result_form, is_length_given, parameter_count, has_allocatable, needs_free, &
            has_final, final_of, &
            has_start, has_given_start, &
                needs_start_code, &
                has_simple_start, has_given_length, write_start, &
                write_literal, write_long_pattern, is_long_pattern, is_text_pattern, is_kind_list, find_specific, write_message, &
            write_format, check_format_statement, &
            format_text, check_format_text, write_spelling, new_name, name_of_text, find_plain_real, find_real, &
            find_complex, find_wide_complex, &
            widen, &
            put_components_image, constant_text, write_letter_set, find_procedure
  public :: d_address, d_length, d_version, d_rank, d_dimension, d_lower, d_extent, d_stride, box_bytes, dimension_place, &
            cobound_place, alignment_of
  public :: is_fixed_result, object_number, box_number, part_number, existing_bytes
  public :: f_none, f_value, f_address, f_box, f_text, f_raw, f_raw_text, f_closure
  public :: has_lower_bound, starts_at_one, lower_is_one, c_name, has_no_label, find_label
  public :: is_elsewhere, is_in_instance, is_in_module, is_same_everywhere, name_of_type, put_owner_name
  public :: name_adapter, is_shared_adapter, first_element
  public :: is_null, put_variable, storage, group, groups, group_limit, open_storage, find_place, needs_adapter, &
               takes_addresses, wanted, &
               wanted_name, &
               wanted_count
  public :: object_record, object, h_none, h_data, h_local, h_parameter, h_indirect, h_value, closure_bytes, is_box, is_short_box, &
            is_text

  ! A box is the descriptor of an array, allocatable variable, pointer or class object, as in ISO_Fortran_binding.h: address, bytes of
  ! an element, version, rank, and for each dimension the first index, the number of elements and the distance between two of them
  ! in bytes. For class the address of the table of the type stands behind them.
  integer, parameter :: of_pointers = 2              ! memory that pointers can reach. Numbers of objects: see docs/ir.md of fortback
  integer, parameter :: d_address = 0, d_length = 8, d_version = 16, d_rank = 20, d_dimension = 24
  integer, parameter :: d_lower = 0, d_extent = 8, d_stride = 16             ! in a dimension
  integer(int64), parameter :: closure_bytes = 16    ! a procedure as value: its address, variables of the procedure around it

  integer, parameter :: limit = 200                  ! components of a type
  integer, parameter :: union_limit = 20             ! in each other
  character(len=10000) :: format_text                ! for check_format_text
  integer :: bad_character = 0, bad_place            ! of the format, and where it stands in the source

  integer, parameter :: h_none = 0
  integer, parameter :: h_data = 1                   ! place = name
  integer, parameter :: h_local = 2                  ! in the local memory
  integer, parameter :: h_value = 3                  ! a parameter with its value
  integer, parameter :: h_parameter = 4              ! a parameter with its address
  integer, parameter :: h_indirect = 5               ! its address is in the local memory

  ! How an argument is passed or a result is given back. Beyond f_value the caller supplies memory for the result
  integer, parameter :: f_none = 0, f_value = 1, f_address = 2
  integer, parameter :: f_box = 3                    ! the address of a box
  integer, parameter :: f_text = 4                   ! address and length
  integer, parameter :: f_raw = 5, f_raw_text = 6    ! the address of the first element, for texts also the length
  integer, parameter :: f_closure = 7

  type :: object_record
    integer :: home
    integer :: unit                                  ! scope of the procedure with this local memory
    integer(int64) :: place
    integer(int64) :: offset                         ! in data
    integer(int64) :: length                         ! place of the length of a text in the local memory, -1: not there
    integer(int64) :: lower                          ! place of the lower bounds of an assumed-shape array, -1: they are 1
    logical :: is_box                                ! the object is found through a box, which is what stands at the home
    integer :: selector                              ! node that an associate name stands for, 0: none
    logical :: is_open                               ! what it needs in the present procedure is calculated
    logical :: is_alias                              ! another name for memory that also has a different one
    logical :: is_of_loop                            ! its memory is only for the implied loop that is being written
    integer :: shares                                ! result of another entry of the procedure that has this memory, 0: none
    integer :: same_as                               ! variable around a loop that has this memory, in shared and reduce, 0: none
  end type object_record
  type(object_record), allocatable :: object(:)      ! for each symbol
  integer(int64), parameter :: lower_is_one = -2     ! whatever the box says: in select rank

  ! Variables with common memory, found by shared_storage
  type :: storage_record
    integer :: group                                 ! 0: memory of its own
    integer(int64) :: offset
  end type storage_record
  type(storage_record), allocatable :: storage(:)    ! for each symbol
  type :: group_record
    integer(int64) :: first, behind                  ! the first byte and the one behind the last, relative to a variable
    integer :: name                                  ! of the data in the output
    logical :: is_saved
    integer(int64) :: place                          ! in the local memory
  end type group_record
  integer, parameter :: group_limit = 5000
  type(group_record) :: group(group_limit)
  type(exact_number) :: last_x, last_y               ! the value that find_plain_real has found, of the node last_number
  integer :: last_number = 0
  integer :: groups

  integer, parameter :: wanted_limit = 1000          ! procedures whose adapter stands in initial values, types with their table as -type
  integer :: wanted(wanted_limit), wanted_name(wanted_limit), wanted_count

  integer, allocatable :: c_name(:)                  ! for each symbol: of a procedure with bind(c), otherwise 0
  logical, allocatable :: is_for_c(:)                ! with bind(c), also without a name
  type(buffer) :: long_name
  integer :: own_names                               ! so far

  integer :: asked(100), asked_count = 0             ! types whose answer of has_final is being found

contains

  subroutine open_objects()
    integer :: s
    allocate (object(symbols_used))
    do s = 1, symbols_used
      object(s)%home = h_none
      object(s)%unit = 0
      object(s)%place = 0
      object(s)%offset = 0
      object(s)%length = -1
      object(s)%lower = -1
      object(s)%is_box = is_box(s)
      object(s)%is_open = .false.
      object(s)%selector = 0
      object(s)%is_alias = .false.
      object(s)%is_of_loop = .false.
      object(s)%same_as = 0
      object(s)%shares = 0
    end do
  end subroutine open_objects

  function ir_type(type) result(t)                   ! of an integer, logical or real value, of a part of a complex one
    integer, intent(in) :: type
    integer :: t
    if (types(type)%base == b_real .or. types(type)%base == b_complex) then
      t = t_f64
      if (types(type)%kind == 2) t = t_f16
      if (types(type)%kind == 4) t = t_f32
      if (types(type)%kind == 10) t = t_x10
      if (types(type)%kind == 16) t = t_x16
      return
    end if
    select case (types(type)%kind)
    case (1)
      t = t_i8
    case (2)
      t = t_i16
    case (4)
      t = t_i32
    case default
      t = t_i64
    end select
    if (types(type)%kind == 16 .and. types(type)%base == b_integer) t = t_i128
    if (is_unsigned(type)) t = unsigned_of(t)
  end function ir_type

  function unsigned_of(type) result(t)               ! the type of the output with the same bytes
    integer, intent(in) :: type
    integer :: t
    t = type
    if (type_is_signed(type)) t = type + t_u64 - t_i64
  end function unsigned_of

  function signed_of(type) result(t)
    integer, intent(in) :: type
    integer :: t
    t = type
    if (.not. type_is_signed(type) .and. .not. type_is_real(type)) t = type + t_i64 - t_u64
  end function signed_of

  function is_value_type(type) result(answer)        ! one register holds a value
    integer, intent(in) :: type
    logical :: answer
    answer = types(type)%base == b_integer .or. types(type)%base == b_logical .or. types(type)%base == b_real
  end function is_value_type

  function is_wide(type) result(answer)              ! a number with 16 bytes, which has no place in a register
    integer, intent(in) :: type
    logical :: answer
    answer = types(type)%kind > 8 .and. (types(type)%base == b_integer .or. types(type)%base == b_real)
  end function is_wide

  function bytes_of_kind(kind) result(bytes)
    integer, intent(in) :: kind
    integer :: bytes
    bytes = kind
    if (kind == 10) bytes = 16
  end function bytes_of_kind

  function bytes_of(type) result(bytes)              ! of one value. -1 and below: a text whose length is not constant
    integer, intent(in) :: type
    integer(int64) :: bytes
    select case (types(type)%base)
    case (b_character)
      bytes = types(type)%length
      if (bytes > 0) bytes = bytes*types(type)%kind
    case (b_derived)
      bytes = symbol(types(type)%symbol)%place
    case (b_complex)
      bytes = 2*bytes_of_kind(types(type)%kind)
    case (b_any, b_nothing)
      bytes = 0
    case default
      bytes = bytes_of_kind(types(type)%kind)
    end select
  end function bytes_of

  function alignment_of(type) result(alignment)
    integer, intent(in) :: type
    integer :: alignment
    alignment = 8
    if (types(type)%base == b_derived .and. .not. types(type)%is_class) alignment = int(symbol(types(type)%symbol)%lower)
    if (types(type)%base == b_character) alignment = max(types(type)%kind, 1)
    if (is_value_type(type) .or. types(type)%base == b_complex) alignment = min(types(type)%kind, 8)
    if (types(type)%kind > 8 .and. types(type)%base /= b_derived .and. types(type)%base /= b_character) alignment = 16
  end function alignment_of

  function box_bytes(rank, is_class) result(bytes)
    integer, intent(in) :: rank
    logical, intent(in) :: is_class
    integer(int64) :: bytes
    bytes = dimension_place(rank + 1, 0)
    if (is_class) bytes = bytes + 8
  end function box_bytes

  function dimension_place(dimension, field) result(place)
    integer, intent(in) :: dimension, field
    integer :: place
    place = d_dimension + 24*(dimension - 1) + field
  end function dimension_place

  function cobound_place(rank, dimension) result(place)          ! in the box of an allocatable coarray: lower and upper bound
    integer, intent(in) :: rank, dimension
    integer(int64) :: place
    place = box_bytes(rank, .true.) + 16*(dimension - 1)
  end function cobound_place

  ! Allocatable, pointer, class, or an array whose bounds are only known when the program runs
  function is_box(s) result(answer)
    integer, intent(in) :: s
    logical :: answer
    answer = .false.
    if (symbol(s)%kind /= s_variable .and. symbol(s)%kind /= s_component .and. symbol(s)%kind /= s_constant) return
    if (symbol(s)%is_procedure) return
    answer = symbol(s)%is_allocatable .or. symbol(s)%is_pointer
    if (symbol(s)%rank /= 0 .and. symbol(s)%elements < 0) answer = .true.
    if (symbol(s)%type > 0) then
      if (types(symbol(s)%type)%is_class .or. types(symbol(s)%type)%base == b_any) answer = .true.
      if (symbol(s)%rank /= 0 .and. types(symbol(s)%type)%length < 0) answer = .true.
    end if
  end function is_box

  ! A scalar pointer or allocatable that is a component or an argument is only its address, because the rest of its box is known
  ! here. A box in the local memory stands for it where one is needed: see widen_box. C gets a box
  function is_short_box(s) result(answer)
    integer, intent(in) :: s
    logical :: answer
    integer :: base, owner
    answer = .false.
    if (s == 0) return
    if (symbol(s)%rank /= 0 .or. symbol(s)%corank /= 0 .or. symbol(s)%type == 0) return
    if (.not. symbol(s)%is_pointer .and. .not. symbol(s)%is_allocatable .or. symbol(s)%is_procedure) return
    if (symbol(s)%kind == s_component) then
      if (symbol(s)%is_optional) return              ! its size is a matter of the object
    else if (symbol(s)%kind == s_variable .and. symbol(s)%argument > 0) then
      owner = scope(symbol(s)%scope)%owner
      if (owner == 0) return
      if (is_for_c(owner)) return
    else
      return
    end if
    if (types(symbol(s)%type)%is_class) return
    base = types(symbol(s)%type)%base
    answer = base == b_integer .or. base == b_logical .or. base == b_real .or. base == b_complex .or. base == b_derived
  end function is_short_box

  function variable_bytes(s) result(bytes)           ! of what stands at the home of the object
    integer, intent(in) :: s
    integer(int64) :: bytes
    if (symbol(s)%is_procedure .and. symbol(s)%kind == s_component) then
      bytes = 8                                      ! packed_closure of the library
    else if (symbol(s)%is_procedure) then
      bytes = closure_bytes
    else if (is_short_box(s)) then
      bytes = 8
    else if (is_box(s)) then
      bytes = box_bytes(symbol(s)%rank, types(symbol(s)%type)%is_class)
      if (symbol(s)%corank > 0 .and. symbol(s)%is_allocatable) bytes = cobound_place(symbol(s)%rank, symbol(s)%corank + 1)
    else
      bytes = symbol(s)%elements*max(bytes_of(symbol(s)%type), 0_int64)
      ! Two objects without components have different addresses. A component without components has no size
      if (bytes == 0 .and. symbol(s)%rank == 0 .and. symbol(s)%kind == s_variable) then
        if (types(symbol(s)%type)%base == b_derived) bytes = 1
      end if
    end if
  end function variable_bytes

  subroutine lay_out_types()
    integer :: s
    logical, allocatable :: is_done(:)
    allocate (is_done(symbols_used))
    do s = 1, symbols_used
      is_done(s) = symbol(s)%kind /= s_type .or. symbol(s)%inner == 0
      if (.not. is_done(s)) is_done(s) = is_pattern(s)           ! only the types made from it have objects
    end do
    do s = 1, symbols_used
      call lay_out_type(s, is_done)
    end do
    deallocate (is_done)
  end subroutine lay_out_types

  recursive subroutine lay_out_type(s, is_done)
    integer, intent(in) :: s
    logical, intent(inout) :: is_done(:)
    integer :: c, e, alignment, largest, depth, m
    integer(int64) :: top
    integer(int64) :: start(union_limit), highest(union_limit)         ! of the unions around the component
    if (is_done(s)) return
    is_done(s) = .true.
    top = 0
    depth = 0
    m = 1
    do while (m <= marks)
      if (mark_owner(m) == symbol(s)%token) exit
      m = m + 1
    end do
    if (m > marks .and. symbol(s)%name > 0) then
      if (is_union(symbol(s)%name)) call reject(symbol(s)%token, 'structure with a union not supported in a module of another file')
    end if
    largest = 1
    if (symbol(s)%token == 0) then                   ! c_ptr
      top = 8
      largest = 8
    end if
    e = scope(symbol(s)%inner)%first
    do while (e /= 0)
      c = entry(e)%symbol
      if (symbol(c)%kind == s_component) then
        call place_unions(s, symbol(c)%token, m, depth, start, highest, top, is_done)
        if (is_automatic(c)) then                    ! its memory belongs to the object, but its size is a matter of the object
          symbol(c)%is_allocatable = .true.
          symbol(c)%is_optional = .true.
        end if
        alignment = component_alignment(c, is_done)
        largest = max(largest, alignment)
        top = alignment*((top + alignment - 1)/alignment)
        symbol(c)%place = top
        top = top + variable_bytes(c)
      end if
      e = entry(e)%next
    end do
    call place_unions(s, 2147483647, m, depth, start, highest, top, is_done)
    symbol(s)%lower = largest
    symbol(s)%place = largest*((top + largest - 1)/largest)
    if (symbol(s)%is_fixed) symbol(s)%place = 8      ! the number of an enumerator
  end subroutine lay_out_type

  function is_union(name) result(answer)             ! old_structures names the type of such a structure union$s
    integer, intent(in) :: name
    logical :: answer
    character(len=6), parameter :: start = 'union$'
    integer :: i, first
    first = spelling%first(name)
    answer = spelling%first(name + 1) - first > 6
    do i = 1, 6
      if (answer) answer = spelling%text%c(first + i - 1) == start(i:i)
    end do
  end function is_union

  recursive function component_alignment(c, is_done) result(alignment)
    integer, intent(in) :: c
    logical, intent(inout) :: is_done(:)
    integer :: alignment
    alignment = 8
    if (is_box(c) .or. symbol(c)%is_procedure) return
    if (types(symbol(c)%type)%base == b_derived) call lay_out_type(types(symbol(c)%type)%symbol, is_done)
    alignment = alignment_of(symbol(c)%type)
  end function component_alignment

  !> The parts of a union begin at the same place. m: the first mark that was not reached yet
  recursive subroutine place_unions(s, next, m, depth, start, highest, top, is_done)
    integer, intent(in) :: s, next                   ! next: token of the next component of type s
    integer, intent(inout) :: m, depth
    integer(int64), intent(inout) :: start(:), highest(:), top
    logical, intent(inout) :: is_done(:)
    integer :: alignment
    do while (m <= marks)
      if (mark_owner(m) /= symbol(s)%token .or. mark_token(m) >= next) return
      select case (mark_kind(m))
      case (m_union)
        if (depth == union_limit) call reject(symbol(s)%token, 'too many unions in each other')
        depth = depth + 1
        alignment = union_alignment(s, m, is_done)
        top = alignment*((top + alignment - 1)/alignment)
        start(depth) = top
        highest(depth) = top
      case (m_map)
        top = start(max(depth, 1))
      case (m_end_map)
        highest(max(depth, 1)) = max(highest(max(depth, 1)), top)
      case (m_end_union)
        top = highest(max(depth, 1))
        depth = max(depth - 1, 0)
      end select
      m = m + 1
    end do
  end subroutine place_unions

  recursive function union_alignment(s, m, is_done) result(largest)
    integer, intent(in) :: s, m                      ! m: of the mark at its beginning
    logical, intent(inout) :: is_done(:)
    integer :: largest, last, depth, e, c
    largest = 1
    depth = 1
    last = m
    do while (depth > 0 .and. last < marks)
      last = last + 1
      if (mark_kind(last) == m_union) depth = depth + 1
      if (mark_kind(last) == m_end_union) depth = depth - 1
    end do
    e = scope(symbol(s)%inner)%first
    do while (e /= 0)
      c = entry(e)%symbol
      if (symbol(c)%kind == s_component .and. symbol(c)%token > mark_token(m) .and. symbol(c)%token <= mark_token(last)) &
        largest = max(largest, component_alignment(c, is_done))
      e = entry(e)%next
    end do
  end function union_alignment

  ! The bounds of dimension k of an array that is no box

  ! ------ Arguments

  ! Callers of a procedure that they know pass single values of arguments that it cannot change. is_known: such a caller
  function passing_of(s, is_known) result(form)
    integer, intent(in) :: s                         ! a dummy argument
    logical, intent(in) :: is_known
    integer :: form
    logical :: is_plain
    is_plain = .not. symbol(s)%is_allocatable .and. .not. symbol(s)%is_pointer .and. &
               (symbol(s)%shape == a_explicit .or. symbol(s)%shape == a_assumed_size)
    form = f_address
    if (is_procedure_kind(s) .or. symbol(s)%is_procedure) then
      form = f_closure
    else if (symbol(s)%type == 0) then
      form = f_none
    else if (symbol(s)%rank > 0 .and. is_plain .and. .not. types(symbol(s)%type)%is_class) then
      form = f_raw
      if (is_text(s)) form = f_raw_text
      if (form == f_raw_text .and. is_like_c(s) .and. types(symbol(s)%type)%length >= 0) form = f_raw
      if (form == f_raw_text .and. symbol(s)%length == 0) then
        if (types(symbol(s)%type)%length < 0 .and. c_name(max(scope(symbol(s)%scope)%owner, 1)) /= 0) form = f_box ! 18.3.7
      end if
    else if (is_box(s)) then
      form = f_box
    else if (is_text(s)) then
      form = f_text
    else if (is_value_type(symbol(s)%type) .and. .not. is_wide(symbol(s)%type) .and. .not. symbol(s)%is_optional) then
      if (symbol(s)%is_value) form = f_value
      if (is_known .and. symbol(s)%intent == intent_in .and. .not. (symbol(s)%is_target .or. symbol(s)%has_any_type .or. &
          symbol(s)%has_any_kind .or. symbol(s)%has_any_rank)) form = f_value
    else if (symbol(s)%is_value .and. .not. symbol(s)%is_optional .and. is_like_c(s) .and. is_c_pointer(symbol(s)%type)) then
      form = f_value
    end if
  end function passing_of

  ! C gets an array, a text and a pointer by value alike: one address. So the interface of a caller can have another one of these
  ! than the procedure
  function is_like_c(s) result(answer)               ! for a dummy argument
    integer, intent(in) :: s
    logical :: answer
    integer :: owner
    answer = .false.
    if (symbol(s)%scope <= 0) return
    owner = scope(symbol(s)%scope)%owner
    if (owner > 0) answer = is_for_c(owner)
  end function is_like_c

  function is_c_pointer(type) result(answer)         ! c_ptr or c_funptr
    integer, intent(in) :: type
    logical :: answer
    answer = .false.
    if (types(type)%base /= b_derived .or. types(type)%is_class) return
    answer = symbol(types(type)%symbol)%token == 0
  end function is_c_pointer

  function is_text(s) result(answer)
    integer, intent(in) :: s
    logical :: answer
    answer = .false.
    if (is_procedure_kind(s) .or. symbol(s)%is_procedure) return
    if (symbol(s)%type > 0) answer = types(symbol(s)%type)%base == b_character
  end function is_text

  function parameter_count(s) result(count)          ! for a dummy argument
    integer, intent(in) :: s
    integer :: count, form
    count = 1
    form = passing_of(s, .true.)
    if (form == f_text .or. form == f_raw_text) count = 2
    if (form == f_none) count = 0
  end function parameter_count

  function result_form(s) result(form)               ! of a procedure: f_none, f_value, f_address or f_box
    integer, intent(in) :: s
    integer :: form, r
    form = f_none
    if (symbol(s)%type == 0) return
    r = symbol(s)%result
    if (r > 0) then
      form = f_address
      if (symbol(r)%is_procedure) return
      form = f_box
      if (is_box(r) .or. symbol(r)%rank > 0) return
    end if
    form = f_box
    if (types(symbol(s)%type)%base == b_character) return
    form = f_address
    if (is_value_type(symbol(s)%type) .and. .not. is_wide(symbol(s)%type)) form = f_value
  end function result_form

  function is_length_given(p) result(answer)         ! a function of character(*): its callers declare the length
    integer, intent(in) :: p
    logical :: answer
    integer :: r
    answer = .false.
    r = symbol(p)%result
    if (r == 0) return
    if (types(symbol(r)%type)%base /= b_character .or. symbol(r)%is_allocatable .or. symbol(r)%is_pointer) return
    answer = types(symbol(r)%type)%length < 0 .and. symbol(r)%length == 0
  end function is_length_given

  function is_fixed_result(s) result(answer)         ! of a function: an array of known size, for which the caller has memory
    integer, intent(in) :: s
    logical :: answer
    integer :: r
    answer = .false.
    r = symbol(s)%result
    if (r <= 0) return
    if (symbol(r)%rank <= 0 .or. symbol(r)%is_procedure .or. symbol(s)%type == 0) return
    answer = .not. is_box(r) .and. types(symbol(r)%type)%base /= b_character
  end function is_fixed_result

  ! Number of a variable for the operation object, 0: its memory can also be reached in another way. The language forbids a program to
  ! change a variable in one way while a procedure uses it in another one, unless it is a target
  recursive function object_number(s) result(number)
    integer, intent(in) :: s
    integer :: number
    logical :: is_open                               ! also others can reach it
    number = 0
    if (is_library .or. s <= 0) return
    if (object(s)%same_as > 0) then
      number = object_number((object(s)%same_as))
      return
    end if
    if (symbol(s)%kind /= s_variable .or. symbol(s)%is_volatile .or. symbol(s)%address > 0 .or. symbol(s)%is_procedure) return
    if (symbol(s)%corank /= 0 .or. symbol(s)%common /= 0 .or. symbol(s)%is_threadprivate .or. symbol(s)%type <= 0) return
    if (object(s)%is_alias) return
    if (allocated(storage)) then
      if (storage(s)%group > 0) return
    end if
    number = 4*s
    is_open = symbol(s)%is_target .or. symbol(s)%is_asynchronous
    if (is_open) number = 4*s + of_pointers
    if (is_open .and. symbol(s)%argument > 0 .or. symbol(s)%is_pointer) number = of_pointers
  end function object_number

  recursive function box_number(s) result(number)              ! the same for its box
    integer, intent(in) :: s
    integer :: number
    if (object(s)%same_as > 0) then
      number = box_number((object(s)%same_as))
      return
    end if
    number = object_number(s)
    if (number == of_pointers .and. symbol(s)%argument > 0) number = 0
    if (number == 0) return
    number = 4*s + 1
    if (symbol(s)%argument > 0 .and. .not. symbol(s)%is_allocatable .and. .not. symbol(s)%is_pointer) number = 4*s + 3
  end function box_number

  function part_number(s, whole) result(number)      ! of a component with memory of its own in the object whole
    integer, intent(in) :: s, whole
    integer :: number
    number = 0
    if (is_library .or. symbol(s)%corank /= 0) return
    if (symbol(s)%is_pointer) number = of_pointers
    if (symbol(s)%is_allocatable) number = -4*s
    if (symbol(s)%is_allocatable .and. (whole == 0 .or. iand(abs(whole), 3) == of_pointers)) number = -4*s - of_pointers
  end function part_number

  function existing_bytes(s) result(bytes)           ! of what stands at the home of the object, 0: not known
    integer, intent(in) :: s
    integer(int64) :: bytes
    bytes = 0
    if (symbol(s)%type <= 0) return
    if (symbol(s)%is_optional .or. symbol(s)%shape == a_assumed_size .or. symbol(s)%rank < 0) return
    bytes = min(max(variable_bytes(s), 0_int64), 1073741824_int64)
  end function existing_bytes

  function is_internal(s) result(answer)             ! a procedure within another one, whose variables it can use
    integer, intent(in) :: s
    logical :: answer
    integer :: owner
    answer = .false.
    if (symbol(s)%is_external .or. .not. is_procedure_kind(s)) return
    owner = scope(symbol(s)%scope)%owner
    if (owner > 0) answer = is_procedure_kind(owner) .or. symbol(owner)%kind == s_program
  end function is_internal

  ! ------ Names in the output: module.procedure. A program begins with the procedure start

  subroutine open_storage()                          ! before the first name
    integer :: s
    if (.not. allocated(long_name%c)) call open_buffer(long_name, 300)
    own_names = 0
    wanted_count = 0
    groups = 0
    allocate (storage(symbols_used))
    do s = 1, symbols_used
      storage(s)%group = 0
      storage(s)%offset = 0
    end do
  end subroutine open_storage

  ! The variable s that a designator with constant indices is a part of, and the bytes in front of this part
  recursive subroutine find_place(n, s, offset, is_known)
    integer, intent(in) :: n
    integer, intent(out) :: s
    integer(int64), intent(out) :: offset
    logical, intent(out) :: is_known
    integer :: a, i, k, c
    integer(int64) :: index, lower, extent, bytes
    logical :: is_constant
    s = 0
    offset = 0
    is_known = .false.
    if (node(n)%kind == e_name) then
      s = node(n)%symbol
      is_known = symbol(s)%kind == s_variable
      return
    end if
    if (node(n)%kind /= e_element .and. node(n)%kind /= e_substring .and. node(n)%kind /= e_member) return
    a = node(n)%child
    call find_place(a, s, offset, is_known)
    if (.not. is_known) return
    c = s                                            ! the object with its bounds: a variable or component
    if (node(a)%kind == e_member .or. node(a)%kind == e_name) c = node(a)%symbol
    is_known = .false.
    if (c == 0) return
    if (is_box(c)) return
    if (node(n)%kind == e_member) then
      if (node(n)%symbol == 0 .or. node(a)%rank > 0) return
      offset = offset + symbol(node(n)%symbol)%place
      is_known = .true.
      return
    end if
    i = node(a)%next
    if (node(n)%kind == e_substring) then            ! t(2:3)
      index = 1
      if (node(node(i)%child)%kind /= e_empty) call find_value(node(i)%child, index, is_constant)
      if (node(node(i)%child)%kind /= e_empty .and. .not. is_constant) return
      offset = offset + (index - 1)*types(node(n)%type)%kind
      is_known = .true.
      return
    end if
    bytes = bytes_of(symbol(c)%type)
    k = 0
    do while (i > 0)
      k = k + 1
      call find_value(i, index, is_constant)
      if (.not. is_constant) return
      call find_bounds_of(c, k, lower, extent)
      offset = offset + (index - lower)*bytes
      bytes = bytes*extent
      i = node(i)%next
    end do
    is_known = .true.
  end subroutine find_place

  function takes_addresses(s) result(answer)         ! callers may know only an interface: of external procedures and those with bind(c)
    integer, intent(in) :: s
    logical :: answer
    answer = symbol(s)%is_external .or. c_name(s) /= 0
  end function takes_addresses

  function needs_adapter(s) result(answer)           ! it gets values where a caller who only knows the interface gives addresses
    integer, intent(in) :: s
    logical :: answer
    integer :: e, i
    answer = .false.
    if (takes_addresses(s) .or. symbol(s)%arguments <= 0) return
    e = scope(symbol(s)%inner)%first
    do i = 1, symbol(s)%arguments
      if (passing_of(entry(e)%symbol, .true.) /= passing_of(entry(e)%symbol, .false.)) answer = .true.
      e = entry(e)%next
    end do
  end function needs_adapter

  function is_kind_list(s) result(answer)            ! integer_kinds of the module iso_fortran_env, ieee_all of ieee_exceptions
    integer, intent(in) :: s
    logical :: answer
    answer = symbol(s)%token == 0 .and. symbol(s)%kind == s_constant .and. symbol(s)%rank == 1
  end function is_kind_list

  function is_interface(s) result(answer)            ! of an external procedure
    integer, intent(in) :: s
    logical :: answer
    answer = symbol(s)%is_external .and. symbol(s)%scope /= global_scope
  end function is_interface

  function takes_the_same(a, b) result(answer)       ! two procedures get their arguments and give their result in the same way
    integer, intent(in) :: a, b
    logical :: answer
    integer :: d, e, i, form
    answer = .false.
    if (symbol(a)%arguments /= symbol(b)%arguments .or. result_form(a) /= result_form(b)) return
    answer = .true.
    if (symbol(a)%arguments <= 0) return
    d = scope(symbol(a)%inner)%first
    e = scope(symbol(b)%inner)%first
    do i = 1, symbol(a)%arguments
      form = passing_of(entry(d)%symbol, .false.)
      if (form /= passing_of(entry(e)%symbol, .false.)) answer = .false.
      if (form == f_value .and. answer) answer = ir_type(symbol(entry(d)%symbol)%type) == ir_type(symbol(entry(e)%symbol)%type)
      d = entry(d)%next
      e = entry(e)%next
    end do
  end function takes_the_same

  function has_definition(interface_symbol) result(answer)     ! the program has the procedure, so no bridge is needed
    integer, intent(in) :: interface_symbol
    logical :: answer
    integer :: s
    answer = .true.
    do s = 1, symbols_used
      if (c_name(s) /= c_name(interface_symbol)) cycle
      if (is_interface(s)) cycle
      if (takes_the_same(s, interface_symbol)) return
    end do
    answer = .false.
  end function has_definition

  subroutine name_symbols()
    integer :: s
    logical :: is_data
    call find_c_names()
    call find_late_bounds()
    call find_small_variables()
    do s = 1, symbols_used
      if (symbol(s)%token == 0 .and. .not. is_kind_list(s)) cycle
      is_data = symbol(s)%argument == 0 .and. (symbol(s)%kind == s_variable .and. symbol(s)%is_saved .or. &
                                               symbol(s)%kind == s_constant .and. .not. symbol(s)%is_known)
      if (.not. is_data .and. symbol(s)%kind /= s_subroutine .and. symbol(s)%kind /= s_function) cycle
      long_name%length = 0
      if (c_name(s) /= 0) then
        call put_text(long_name, '.')
        call put_name(long_name, spelling, c_name(s))
        if (has_no_label(s)) then                    ! each such procedure is another one
          call put_digits(s)
          call close_name(symbol(s)%place)
          cycle
        end if
        if (is_linked .and. is_interface(s) .and. .not. has_definition(s)) then
          call put_text(long_name, '.')              ! each interface has its own bridge, because their arguments can differ
          call put_digits(s)
        end if
        call close_name(symbol(s)%place)
        cycle
      end if
      if (symbol(s)%is_external .and. .not. is_data) then
        call put_text(long_name, '.')                ! no name in assembly begins like this
      else
        call put_owner(symbol(s)%scope)
      end if
      call put_name(long_name, spelling, symbol(s)%name)
      if (scope(symbol(s)%scope)%is_block .and. is_data) then    ! several blocks can have the same names
        call put_text(long_name, '.')
        call put_digits(symbol(s)%scope)
      end if
      if (is_linked .and. symbol(s)%is_external .and. .not. is_data) call put_text(long_name, '_')   ! the name in C is another
      call close_name(symbol(s)%place)
      if (.not. is_data .and. symbol(s)%kind /= s_constant) call share_name(s)
    end do
  end subroutine name_symbols

  function has_no_label(s) result(answer)            ! bind(c, name = '') or in another procedure: C knows it only by a pointer
    integer, intent(in) :: s
    logical :: answer
    integer :: n
    answer = .false.
    n = c_name(s)
    if (n == 0) return
    answer = spelling%first(n + 1) == spelling%first(n) .or. is_internal(s)
  end function has_no_label

  subroutine find_c_names()                          ! bind(c), bind(c, name = 'x'): a procedure has the same name everywhere
    integer :: n, s
    allocate (c_name(symbols_used), is_for_c(symbols_used))
    do s = 1, symbols_used
      c_name(s) = 0
      is_for_c(s) = .false.
    end do
    do n = 1, nodes
      if (node(n)%kind /= r_language_binding_spec) cycle
      do s = 1, symbols_used
        if (.not. is_procedure_kind(s) .or. symbol(s)%token == 0) cycle
        if (statement_of(symbol(s)%token) /= statement_of(node(n)%token)) cycle
        call find_label(n, symbol(s)%name, c_name(s))
        is_for_c(s) = .true.
        if (symbol(s)%is_external .and. has_no_label(s)) c_name(s) = 0             ! found by its name in Fortran
      end do
    end do
    do s = 1, symbols_used
      if (c_name(s) /= 0 .or. .not. is_procedure_kind(s)) cycle
      call find_declaration(s, n)
      if (n > 0) c_name(s) = c_name(n)
      if (n > 0) is_for_c(s) = is_for_c(s) .or. is_for_c(n)
    end do
    do s = 1, symbols_used                           ! procedure(p) :: s has bind(c) if p has it (15.4.3.6)
      if (c_name(s) /= 0 .or. .not. is_procedure_kind(s) .or. .not. symbol(s)%is_external) cycle
      if (symbol(s)%inner == 0 .or. symbol(s)%argument > 0 .or. symbol(s)%is_pointer) cycle
      n = scope(symbol(s)%inner)%owner
      if (n == 0 .or. n == s) cycle
      if (c_name(n) /= 0) c_name(s) = symbol(s)%name
      if (is_for_c(n)) is_for_c(s) = .true.
    end do
  end subroutine find_c_names

  subroutine find_label(n, name, label)              ! n: bind(c, name = 'x') for something with this name
    integer, intent(in) :: n, name
    integer, intent(out) :: label
    integer :: i, byte
    label = name
    if (node(n)%child == 0) return
    long_name%length = 0
    do i = 1, filled_length(node(n)%child)
      call find_character(node(n)%child, i, byte)
      if (byte < 0) call reject(node(n)%token, 'name for C not supported here')
      if (byte == 32 .and. long_name%length == 0) cycle          ! blanks around the name do not count
      call put_byte_to(long_name, byte)
    end do
    do while (long_name%length > 0)
      if (long_name%c(long_name%length) /= ' ') exit
      long_name%length = long_name%length - 1
    end do
    call enter_name(spelling, long_name%c(1:long_name%length), label)
  end subroutine find_label

  ! real :: x(product([2, 3])), character(len=storage_size(a)) :: t in the main program: made when it starts
  subroutine find_late_bounds()
    integer :: s, owner
    logical :: is_late
    do s = 1, symbols_used
      if (symbol(s)%kind /= s_variable .or. .not. symbol(s)%is_saved) cycle
      if (symbol(s)%is_allocatable .or. symbol(s)%is_pointer) cycle
      is_late = has_given_length(s)
      if (symbol(s)%rank >= 1 .and. symbol(s)%elements < 0) is_late = .true.
      if (.not. is_late) cycle
      owner = scope(symbol(s)%scope)%owner
      if (owner > 0) then
        if (symbol(owner)%kind == s_program .and. symbol(s)%start == 0) then
          symbol(s)%is_saved = .false.
          cycle
        end if
      end if
      call reject(symbol(s)%token, 'bounds not supported here')
    end do
  end subroutine find_late_bounds

  ! Small variables of the main program stand in its local memory, where they can be in registers. The program ends with it, so
  ! nobody sees that they are not saved. Those with a value from the beginning stay in the data
  subroutine find_small_variables()
    integer, parameter :: small = 1024               ! bytes
    logical, allocatable :: has_data(:)
    integer :: s, n, owner, base
    allocate (has_data(symbols_used))
    do s = 1, symbols_used
      has_data(s) = .false.
    end do
    do n = 1, nodes
      if (node(n)%kind == r_data_stmt_object) call mark_names(node(n)%child, has_data)
    end do
    do s = 1, symbols_used
      if (symbol(s)%kind /= s_variable .or. .not. symbol(s)%is_saved .or. symbol(s)%type <= 0) cycle
      owner = scope(symbol(s)%scope)%owner
      if (owner <= 0) cycle
      if (symbol(owner)%kind /= s_program) cycle
      if (scope(symbol(s)%scope)%is_block) cycle     ! entered several times
      if (symbol(s)%start > 0 .or. has_data(s) .or. symbol(s)%is_threadprivate .or. symbol(s)%corank /= 0) cycle
      if (symbol(s)%common /= 0 .or. storage(s)%group > 0 .or. symbol(s)%address > 0 .or. c_name(s) /= 0) cycle
      base = types(symbol(s)%type)%base
      if (base == b_derived .or. base == b_any .or. types(symbol(s)%type)%is_class .or. symbol(s)%is_procedure) cycle
      if (symbol(s)%is_target) cycle                 ! an initial value can be its address
      if (.not. is_box(s)) then
        if (symbol(s)%elements < 0 .or. bytes_of(symbol(s)%type) < 0) cycle
        if (symbol(s)%elements*bytes_of(symbol(s)%type) > small) cycle
      end if
      symbol(s)%is_saved = .false.
    end do
  end subroutine find_small_variables

  recursive subroutine mark_names(n, is_marked)      ! all variables in the expression n and behind it
    integer, intent(in) :: n
    logical, intent(inout) :: is_marked(:)
    integer :: k
    k = n
    do while (k > 0)
      if (node(k)%kind == e_name .and. node(k)%symbol > 0) is_marked(node(k)%symbol) = .true.
      call mark_names(node(k)%child, is_marked)
      k = node(k)%next
    end do
  end subroutine mark_names

  subroutine share_name(s)                           ! the body of a module procedure in a submodule has the name of the interface
    integer, intent(in) :: s
    integer :: declared
    call find_declaration(s, declared)
    if (declared > 0) symbol(s)%place = symbol(declared)%place
  end subroutine share_name

  subroutine find_declaration(s, declared)           ! of the body s in a submodule: the interface in an ancestor, 0: none
    integer, intent(in) :: s
    integer, intent(out) :: declared
    integer :: owner, i
    declared = 0
    owner = scope(symbol(s)%scope)%owner
    if (owner == 0) return
    if (symbol(owner)%kind /= s_module) return
    if (symbol(owner)%parent == 0) return
    do i = 1, s - 1
      if (symbol(i)%name == symbol(s)%name .and. symbol(i)%is_module_procedure .and. is_procedure_kind(i)) then
        if (is_ancestor(scope(symbol(i)%scope)%owner, owner)) declared = i
      end if
    end do
  end subroutine find_declaration

  function is_ancestor(module, submodule) result(answer)         ! or the submodule itself
    integer, intent(in) :: module, submodule
    logical :: answer
    integer :: place
    place = symbol(submodule)%inner
    answer = .false.
    do while (place > 0 .and. .not. answer)
      answer = place == symbol(module)%inner
      place = scope(place)%outer
    end do
  end function is_ancestor

  recursive subroutine put_owner(place)
    integer, intent(in) :: place
    integer :: s
    s = scope(place)%owner
    if (s == 0) return
    if (.not. symbol(s)%is_external) call put_owner(symbol(s)%scope)
    if (symbol(s)%kind == s_module .and. symbol(s)%parent > 0) then      ! a module can have the name of a submodule
      call put_name(long_name, spelling, symbol(symbol(s)%parent)%name)
      call put_text(long_name, '..')
    end if
    if (symbol(s)%name > 0) call put_name(long_name, spelling, symbol(s)%name)
    if (symbol(s)%name == 0) call put_digits(place)  ! block data without a name
    call put_text(long_name, '.')
    if (.not. scope(place)%is_block) return          ! a block, or the instance of a template
    call put_digits(place)
    call put_text(long_name, '.')
  end subroutine put_owner

  subroutine put_digits(number)
    integer, intent(in) :: number
    integer :: digits
    digits = number
    do while (digits > 0)
      call put_byte_to(long_name, 48 + mod(digits, 10))
      digits = digits/10
    end do
  end subroutine put_digits

  subroutine close_name(name)
    integer(int64), intent(out) :: name
    integer :: n
    call enter_name(spelling, long_name%c(1:long_name%length), n)
    name = n
  end subroutine close_name

  subroutine new_name(name)                          ! data without a name in the program
    integer, intent(out) :: name
    integer(int64) :: long
    own_names = own_names + 1
    long_name%length = 0
    call put_text(long_name, '.')
    if (is_library) call put_text(long_name, '.x')   ! .x1 is the name x1 in C
    call put_digits(own_names)
    call close_name(long)
    name = int(long)
  end subroutine new_name

  function is_elsewhere(s) result(answer)            ! declared by the interface of a module of another object file
    integer, intent(in) :: s
    logical :: answer
    answer = .false.
    if (.not. makes_objects .or. symbol(s)%token == 0) return
    answer = has_rule((token(symbol(s)%token)%place), rule_elsewhere)
    if (answer) answer = .not. is_in_instance(s)
  end function is_elsewhere

  !> Of a template. Each object file has its own instances, also of templates in modules of other files
  function is_in_instance(s) result(answer)
    integer, intent(in) :: s
    logical :: answer
    integer :: place
    answer = .false.
    place = symbol(s)%scope
    do while (place > 0 .and. .not. answer)
      answer = scope(place)%is_instance
      place = scope(place)%outer
    end do
  end function is_in_instance

  function is_in_module(s) result(answer)            ! other object files can use it
    integer, intent(in) :: s
    logical :: answer
    integer :: owner
    answer = .false.
    if (scope(symbol(s)%scope)%is_block) return
    owner = scope(symbol(s)%scope)%owner
    if (owner > 0) answer = symbol(owner)%kind == s_module
  end function is_in_module

  function is_same_everywhere(type) result(answer)   ! its table has the same name in all object files
    integer, intent(in) :: type
    logical :: answer
    answer = types(type)%symbol == 0
    if (.not. answer) answer = is_in_module(types(type)%symbol)
  end function is_same_everywhere

  subroutine name_of_type(prefix, type, number, place)           ! number: of a type of the language
    character(len=*), intent(in) :: prefix
    integer, intent(in) :: type, number
    integer, intent(out) :: place
    integer(int64) :: long
    integer :: s
    s = types(type)%symbol
    long_name%length = 0
    call put_text(long_name, prefix)
    if (s == 0) then
      call put_text(long_name, '.')
      call put_digits(number)
    else
      call put_owner(symbol(s)%scope)
      call put_name(long_name, spelling, symbol(s)%name)
      call put_kinds(s)
    end if
    call close_name(long)
    place = int(long)
  end subroutine name_of_type

  recursive subroutine put_kinds(s)                  ! the values that distinguish the instances of a type with parameters
    integer, intent(in) :: s
    integer :: e, k
    if (symbol(s)%parent > 0) call put_kinds(symbol(s)%parent)
    if (symbol(s)%result == 0) return
    e = scope(symbol(s)%inner)%first
    do while (e > 0)
      k = entry(e)%symbol
      if (symbol(k)%kind == s_constant) then
        call put_text(long_name, '.')
        call put_decimal(long_name, symbol(k)%value)
      end if
      e = entry(e)%next
    end do
  end subroutine put_kinds

  subroutine put_owner_name(s, behind, place)        ! module.s and what stands behind it
    integer, intent(in) :: s
    character(len=*), intent(in) :: behind
    integer, intent(out) :: place
    integer(int64) :: long
    long_name%length = 0
    call put_owner(symbol(s)%scope)
    call put_name(long_name, spelling, symbol(s)%name)
    call put_text(long_name, behind)
    call close_name(long)
    place = int(long)
  end subroutine put_owner_name

  subroutine name_of_text(prefix, name, number, place)           ! prefix, a name of the program, a number if it is not 0
    character(len=*), intent(in) :: prefix
    integer, intent(in) :: name, number
    integer, intent(out) :: place
    integer(int64) :: long
    long_name%length = 0
    call put_text(long_name, prefix)
    call put_name(long_name, spelling, name)
    if (number > 0) call put_text(long_name, '.')
    if (is_library) call put_text(long_name, 'x')
    if (number > 0) call put_digits(number)
    call close_name(long)
    place = int(long)
  end subroutine name_of_text

  ! A procedure of the runtime library by its name and what is written behind it: sin and _r8. 0: none
  subroutine find_specific(s)                        ! of an intrinsic function in the runtime library, if it is there
    integer, intent(inout) :: s
    integer :: name, found
    if (.not. allocated(long_name%c)) call open_buffer(long_name, 300)
    call name_of_text('specific_', symbol(s)%name, 0, name)
    call find_procedure(name, '', found)
    if (found > 0) s = found
  end subroutine find_specific

  subroutine find_procedure(name, suffix, s)
    integer, intent(in) :: name
    character(len=*), intent(in) :: suffix
    integer, intent(out) :: s
    integer(int64) :: long
    integer :: i
    long_name%length = 0
    call put_name(long_name, spelling, name)
    call put_text(long_name, suffix)
    call close_name(long)
    do i = symbols_used, 1, -1                       ! the library stands behind the program
      if (symbol(i)%name == int(long) .and. is_procedure_kind(i)) then
        s = i
        if (.not. symbol(i)%is_external .and. is_in_library(i)) return
      end if
    end do
    s = 0
    if (is_left_out(int(long))) call reject(1, 'the whole runtime library is needed')         ! the command ffc gives it then
  end subroutine find_procedure

  function is_in_library(s) result(answer)           ! in a module ffc_rt_..., without the fast forms, see find_fast_form
    integer, intent(in) :: s
    logical :: answer
    character(len=7), parameter :: beginning = 'ffc_rt_'
    character(len=7), parameter :: others(2) = ['fast   ', 'special']
    integer :: owner, first, i, k, length
    logical :: is_other
    answer = .false.
    owner = scope(symbol(s)%scope)%owner
    if (owner == 0) return
    if (symbol(owner)%kind /= s_module) return
    first = spelling%first(symbol(owner)%name)
    length = spelling%first(symbol(owner)%name + 1) - first
    if (length < len(beginning)) return
    do i = 1, len(beginning)
      if (spelling%text%c(first + i - 1) /= beginning(i:i)) return
    end do
    do k = 1, 2
      is_other = .true.                              ! the last word, also of ffc_rt_fma_fast
      do i = 1, len_trim(others(k))
        if (spelling%text%c(first + length - len_trim(others(k)) + i - 1) /= others(k)(i:i)) is_other = .false.
      end do
      if (is_other) return
    end do
    answer = .true.
  end function is_in_library

  ! ------ Initial values

  recursive function has_allocatable(type) result(answer)
    integer, intent(in) :: type
    logical :: answer
    integer :: e, s
    answer = .false.
    if (base_of(type) /= b_derived) return
    if (symbol(types(type)%symbol)%inner == 0) return
    e = scope(symbol(types(type)%symbol)%inner)%first
    do while (e /= 0)
      s = entry(e)%symbol
      if (symbol(s)%kind == s_component .and. .not. symbol(s)%is_procedure) then
        if (symbol(s)%is_allocatable) answer = .true.
        if (.not. symbol(s)%is_pointer .and. .not. answer) answer = has_allocatable(symbol(s)%type)
      end if
      if (answer) return
      e = entry(e)%next
    end do
  end function has_allocatable

  recursive function has_pointer_part(type) result(answer)       ! a part of an object can be memory of something else
    integer, intent(in) :: type
    logical :: answer
    integer :: e, s, i
    answer = types(type)%is_class
    if (answer .or. types(type)%base /= b_derived) return
    if (symbol(types(type)%symbol)%inner == 0) return
    do i = 1, asked_count                            ! a list has components of its own type
      if (asked(i) == type) return
    end do
    if (asked_count == size(asked)) call reject(symbol(types(type)%symbol)%token, 'types in types: too many')
    asked_count = asked_count + 1
    asked(asked_count) = type
    e = scope(symbol(types(type)%symbol)%inner)%first
    do while (e /= 0 .and. .not. answer)
      s = entry(e)%symbol
      e = entry(e)%next
      if (symbol(s)%kind /= s_component .or. symbol(s)%is_procedure) cycle
      answer = symbol(s)%is_pointer
      if (.not. answer) answer = has_pointer_part(symbol(s)%type)
    end do
    asked_count = asked_count - 1
  end function has_pointer_part

  recursive function has_assigned_part(type) result(answer)      ! a component whose type has a defined assignment
    integer, intent(in) :: type
    logical :: answer
    integer :: e, s, i
    answer = .false.
    if (types(type)%base /= b_derived) return
    if (symbol(types(type)%symbol)%inner == 0) return
    do i = 1, asked_count                            ! a list has components of its own type
      if (asked(i) == type) return
    end do
    if (asked_count == size(asked)) call reject(symbol(types(type)%symbol)%token, 'types in types: too many')
    asked_count = asked_count + 1
    asked(asked_count) = type
    e = scope(symbol(types(type)%symbol)%inner)%first
    do while (e /= 0 .and. .not. answer)
      s = entry(e)%symbol
      e = entry(e)%next
      if (symbol(s)%kind /= s_component .or. symbol(s)%is_procedure .or. symbol(s)%is_pointer) cycle
      if (types(symbol(s)%type)%base /= b_derived) cycle
      answer = find_component(types(symbol(s)%type)%symbol, n_assignment) > 0
      if (.not. answer) answer = has_assigned_part(symbol(s)%type)
    end do
    asked_count = asked_count - 1
  end function has_assigned_part

  recursive function needs_free(type) result(answer) ! something is to be done when a value ends
    integer, intent(in) :: type
    logical :: answer
    answer = has_allocatable(type)
    if (.not. answer) answer = has_final(type)
  end function needs_free

  recursive function has_final(type) result(answer)
    integer, intent(in) :: type
    logical :: answer
    integer :: e, s, i
    answer = .false.
    if (without_final .or. types(type)%base /= b_derived) return
    answer = symbol(types(type)%symbol)%first_specific > 0
    if (answer .or. symbol(types(type)%symbol)%inner == 0) return
    do i = 1, asked_count                            ! a list has components of its own type
      if (asked(i) == type) return
    end do
    if (asked_count == size(asked)) call reject(symbol(types(type)%symbol)%token, 'types in types: too many')
    asked_count = asked_count + 1
    asked(asked_count) = type
    e = scope(symbol(types(type)%symbol)%inner)%first
    do while (e /= 0 .and. .not. answer)
      s = entry(e)%symbol
      if (symbol(s)%kind == s_component .and. .not. symbol(s)%is_procedure .and. .not. symbol(s)%is_pointer) &
        answer = has_final(symbol(s)%type)
      e = entry(e)%next
    end do
    asked_count = asked_count - 1
  end function has_final

  function final_of(type, rank) result(s)            ! the procedure for an object of this rank, 0: none
    integer, intent(in) :: type, rank
    integer :: s, i, f, d
    s = 0
    if (without_final .or. types(type)%base /= b_derived) return
    i = symbol(types(type)%symbol)%first_specific
    do while (i > 0)
      f = find_outward(specific(i)%scope, specific(i)%name)
      if (f == 0) call reject(symbol(types(type)%symbol)%token, 'final: no such procedure')
      if (symbol(f)%kind == s_generic) f = symbol(f)%result
      if (f > 0) then
        if (symbol(f)%kind /= s_subroutine .or. symbol(f)%arguments /= 1) &
          call reject(symbol(types(type)%symbol)%token, 'final: a subroutine with one argument is needed')
        d = entry(scope(symbol(f)%inner)%first)%symbol
        if (types(symbol(d)%type)%symbol == types(type)%symbol .and. (symbol(d)%rank == rank .or. symbol(d)%rank < 0 .and. s &
            == 0)) s = f
      end if
      i = specific(i)%next
    end do
  end function final_of

  function is_automatic(s) result(answer)            ! a component whose size a len parameter gives
    integer, intent(in) :: s
    logical :: answer
    answer = .false.
    if (symbol(s)%is_allocatable .or. symbol(s)%is_pointer .or. symbol(s)%is_procedure .or. symbol(s)%type == 0) return
    answer = symbol(s)%rank > 0 .and. symbol(s)%shape == a_explicit .and. symbol(s)%elements < 0
    if (.not. answer) answer = types(symbol(s)%type)%base == b_character .and. types(symbol(s)%type)%length < 0
  end function is_automatic

  ! The first value of an object of this type is more than data: sizes that len parameters give, or values to calculate
  recursive function needs_start_code(type) result(answer)
    integer, intent(in) :: type
    logical :: answer
    integer :: e, s, owner
    answer = .false.
    if (types(type)%base /= b_derived) return
    owner = types(type)%symbol
    if (symbol(owner)%inner == 0) return
    if (symbol(owner)%cobounds > 0) then             ! looked at already
      answer = symbol(owner)%cobounds == 2
      return
    end if
    symbol(owner)%cobounds = 1
    e = scope(symbol(owner)%inner)%first
    do while (e /= 0)
      s = entry(e)%symbol
      if (symbol(s)%kind == s_component .and. .not. answer) then
        if (symbol(s)%is_optional .or. symbol(s)%is_fixed) then
          answer = .true.
        else if (has_given_length(s)) then
          answer = .true.                            ! an allocatable text with the length of a parameter
        else if (symbol(s)%start > 0) then
          answer = .not. has_simple_start(s)
        else if (.not. symbol(s)%is_pointer .and. .not. symbol(s)%is_procedure .and. .not. symbol(s)%is_allocatable) then
          answer = needs_start_code(symbol(s)%type)
        end if
      end if
      e = entry(e)%next
    end do
    if (answer) symbol(owner)%cobounds = 2
  end function needs_start_code

  function has_start(type) result(answer)            ! a new variable of this type has a value
    integer, intent(in) :: type
    logical :: answer
    answer = begins_with_value(type, .true.)
  end function has_start

  ! An argument with intent(out) gets values. Programs rely on it that pointers of a type without any stay associated
  function has_given_start(type) result(answer)
    integer, intent(in) :: type
    logical :: answer
    answer = begins_with_value(type, .false.)
  end function has_given_start

  recursive function begins_with_value(type, counts_pointers) result(answer)
    integer, intent(in) :: type
    logical, intent(in) :: counts_pointers
    logical :: answer
    integer :: e, s
    answer = .false.
    if (type == 0) return                            ! a procedure
    if (types(type)%base /= b_derived) return
    if (symbol(types(type)%symbol)%inner == 0) return
    e = scope(symbol(types(type)%symbol)%inner)%first
    do while (e /= 0)
      s = entry(e)%symbol
      if (symbol(s)%kind == s_component) then
        if (symbol(s)%start > 0 .or. symbol(s)%is_allocatable) answer = .true.
        if (counts_pointers .and. (symbol(s)%is_pointer .or. symbol(s)%is_procedure)) answer = .true.
        if (symbol(s)%is_fixed) answer = .true.      ! a len parameter
        if (fills_types .and. .not. answer) answer = has_unset(s)
        if (.not. answer .and. .not. symbol(s)%is_pointer) answer = begins_with_value(symbol(s)%type, counts_pointers)
      end if
      if (answer) return
      e = entry(e)%next
    end do
  end function begins_with_value

  ! ------ Values of variables that the program does not give any, with the options -finit-... of gfortran

  function has_unset(s) result(answer)               ! such a variable or component has one
    integer, intent(in) :: s
    logical :: answer
    integer :: unit
    integer(int64) :: low, high
    call find_unset(s, unit, low, high)
    answer = unit > 0
  end function has_unset

  subroutine find_unset(s, unit, low, high)          ! unit: bytes that have this value again and again, 0: none
    integer, intent(in) :: s
    integer, intent(out) :: unit
    integer(int64), intent(out) :: low, high
    integer :: base, owner
    unit = 0
    low = 0
    high = 0
    if (symbol(s)%type == 0 .or. symbol(s)%token == 0 .or. symbol(s)%argument > 0 .or. symbol(s)%start > 0) return
    if (.not. has_rule((token(symbol(s)%token)%place), rule_unset)) return
    if (symbol(s)%is_allocatable .or. symbol(s)%is_pointer .or. symbol(s)%is_procedure) return
    if (symbol(s)%kind == s_variable) then
      if (storage(s)%group > 0) return
      owner = scope(symbol(s)%scope)%owner
      if (owner > 0) then
        if (symbol(owner)%kind == s_module) return
      end if
    end if
    base = types(symbol(s)%type)%base
    unit = types(symbol(s)%type)%kind
    if (base == b_integer .and. fills_integers) then
      low = unset_integer
      high = ishft(low, -63)*(-1)
    else if (base == b_logical .and. unset_logical > 0) then
      low = unset_logical - 1
    else if (base == b_character .and. unset_text >= 0) then
      low = unset_text
    else if ((base == b_real .or. base == b_complex) .and. unset_real > 0) then
      if (unset_real > 1) call find_special_real(unit, unset_real, low, high)
      if (unit == 10) unit = 16
    else
      unit = 0
    end if
  end subroutine find_unset

  subroutine find_special_real(kind, which, low, high)       ! 2: inf, 3: -inf, 4: nan, 5: nan that signals
    integer, intent(in) :: kind, which
    integer(int64), intent(out) :: low, high
    integer :: digits                                ! bits behind the exponent, in the word that has it
    integer(int64) :: word
    digits = 52
    if (kind == 4) digits = 23
    if (kind == 2) digits = 10
    if (kind == 16) digits = 48
    if (kind == 10) digits = 0
    word = ishft(2047_int64, digits)
    if (kind == 4) word = ishft(255_int64, digits)
    if (kind == 2) word = ishft(31_int64, digits)
    if (kind == 2 .and. which == 3) word = ior(word, ishft(1_int64, 15))
    if (kind >= 10) word = ishft(32767_int64, digits)
    if (which == 3 .and. kind == 4) word = ior(word, ishft(1_int64, 31))
    if (which == 3 .and. (kind == 8 .or. kind == 16)) word = ior(word, ishft(1_int64, 63))
    if (which == 3 .and. kind == 10) word = ior(word, ishft(1_int64, 15))
    if (which >= 4 .and. kind /= 10) word = ior(word, ishft(1_int64, digits + 3 - which))
    low = word
    high = 0
    if (kind < 10) return
    high = word
    low = 0
    if (kind == 10) low = ishft(1_int64, 63)
    if (kind == 10 .and. which >= 4) low = ior(low, ishft(1_int64, 66 - which))
  end subroutine find_special_real

  ! The bytes of such a value are known now. Other values are calculated when the program starts
  recursive subroutine find_simple_start(n, type, answer)          ! can the value stand in the data?
    integer, intent(in) :: n, type                   ! the value, the type of the variable
    logical, intent(out) :: answer
    integer :: a, base
    integer(int64) :: value
    base = types(type)%base
    answer = .false.
    select case (node(n)%kind)
    case (e_constructor)
      a = first_element(n)
      if (a /= node(n)%child) then                   ! [real :: 1, 2] is one of numbers of the same type
        answer = same_kind(node(n)%type, type)
        if (.not. answer) return
      end if
      do while (a > 0)
        if (constant_behind(a) > 0) then
          answer = same_kind(node(a)%type, type)
        else
          answer = node(a)%rank == 0 .and. node(a)%kind /= e_implied_do
        end if
        if (.not. answer) return
        if (constant_behind(a) > 0) call find_simple_start(constant_behind(a), type, answer)
        if (constant_behind(a) == 0) call find_simple_start(a, type, answer)
        if (.not. answer) return
        a = node(a)%next
      end do
      answer = .true.
    case default
      if (converted_behind(n) > 0) then
        if (same_kind(node(n)%type, type)) call find_simple_numbers(converted_behind(n), answer)
        return
      end if
      if (node(n)%rank > 0) return
      select case (base)
      case (b_integer, b_logical)
        call find_value(n, value, answer)
        if (types(node(n)%type)%base /= base) answer = .false.
      case (b_real)
        call find_plain_real(n, answer)
      case (b_complex)
        if (node(n)%kind == e_complex) then
          call find_plain_real(node(n)%child, answer)
          if (answer) call find_plain_real(node(node(n)%child)%next, answer)
        else if (types(node(n)%type)%base == b_complex .or. types(node(n)%type)%base == b_real .or. &
                 types(node(n)%type)%base == b_integer) then
          call find_known_number(n, last_x, last_y, answer)
          last_number = 0
        end if
      case (b_character)
        answer = is_plain_text(n) .and. types(type)%length >= 0
        if (answer) answer = types(node(n)%type)%base == b_character .and. types(node(n)%type)%kind == types(type)%kind
      case (b_derived)
        call find_simple_structure(structure_of(n), type, answer)
      end select
    end select
  end subroutine find_simple_start

  ! real(TABLE, kind) of a constant array: the constructor of its values, 0: something else
  function converted_behind(n) result(value)
    integer, intent(in) :: n
    integer :: value
    value = 0
    if (node(n)%kind /= e_intrinsic .or. node(n)%rank == 0) return
    if (node(n)%symbol /= i_real) return
    value = constant_behind(part(n, 2))
  end function converted_behind

  recursive function elements_of(n) result(count)    ! of a constructor of single values and constants
    integer, intent(in) :: n
    integer(int64) :: count
    integer :: a
    count = 0
    a = first_element(n)
    do while (a > 0)
      if (constant_behind(a) > 0) then
        count = count + elements_of(constant_behind(a))
      else
        count = count + 1
      end if
      a = node(a)%next
    end do
  end function elements_of

  function source_behind(n, elements) result(value)  ! the constructor in reshape(SOURCE, shape) with as many elements, or 0
    integer, intent(in) :: n
    integer(int64), intent(in) :: elements
    integer :: value
    value = 0
    if (node(n)%kind /= e_intrinsic) return
    if (node(n)%symbol /= i_reshape .or. part(n, 4) > 0) return
    if (node(part(n, 2))%kind == e_named .or. node(part(n, 3))%kind == e_named) return
    value = part(n, 2)
    if (node(value)%kind /= e_constructor) value = constant_behind(value)
    if (value == 0) return
    if (elements_of(value) /= elements) value = 0
  end function source_behind

  recursive subroutine find_simple_numbers(n, answer)          ! are all elements of the constructor whole or real numbers?
    integer, intent(in) :: n
    logical, intent(out) :: answer
    integer :: a
    a = first_element(n)
    answer = a == node(n)%child
    do while (a > 0 .and. answer)
      if (constant_behind(a) > 0) then
        call find_simple_numbers(constant_behind(a), answer)
      else
        answer = node(a)%rank == 0 .and. node(a)%kind /= e_implied_do .and. &
                 (types(node(a)%type)%base == b_integer .or. types(node(a)%type)%base == b_real)
        if (answer) call find_plain_real(a, answer)
      end if
      a = node(a)%next
    end do
  end subroutine find_simple_numbers

  function is_character_of_code(n) result(answer)    ! achar(10)
    integer, intent(in) :: n
    logical :: answer
    answer = .false.
    if (node(n)%kind /= e_intrinsic .or. node(n)%rank /= 0) return
    if (node(n)%symbol /= i_achar .and. node(n)%symbol /= i_char) return
    answer = node(part(n, 2))%kind /= e_named
  end function is_character_of_code

  recursive function is_plain_text(n) result(answer) ! 'ab' // 'c' // achar(10)
    integer, intent(in) :: n
    logical :: answer
    integer(int64) :: code
    answer = node(n)%kind == e_literal .and. types(node(n)%type)%base == b_character
    if (node(n)%kind == e_parentheses) answer = is_plain_text(node(n)%child)
    if (is_character_of_code(n)) call find_value(part(n, 2), code, answer)
    if (node(n)%kind /= e_binary .or. node(n)%symbol /= op_join) return
    if (is_plain_text(node(n)%child)) answer = is_plain_text(node(node(n)%child)%next)
  end function is_plain_text

  function same_kind(a, b) result(answer)            ! of numbers or logical values
    integer, intent(in) :: a, b
    logical :: answer
    integer :: base
    base = types(a)%base
    answer = base == b_integer .or. base == b_logical .or. base == b_real .or. base == b_complex
    if (base /= types(b)%base .or. types(a)%kind /= types(b)%kind) answer = .false.
  end function same_kind

  function constant_behind(n) result(value)          ! the constructor of a constant array that n names, 0: something else
    integer, intent(in) :: n
    integer :: value
    value = 0
    if (node(n)%kind /= e_name .or. node(n)%rank == 0) return
    if (symbol(node(n)%symbol)%kind /= s_constant) return
    value = symbol(node(n)%symbol)%start
    if (value == 0) return
    if (node(value)%kind /= e_constructor) value = 0
  end function constant_behind

  function first_element(n) result(a)                ! of a constructor, behind its type
    integer, intent(in) :: n
    integer :: a
    a = node(n)%child
    if (a > 0) then
      if (node(a)%kind == e_typed) a = node(a)%next
    end if
  end function first_element

  recursive function structure_of(n) result(value)   ! the constructor behind the name of a constant
    integer, intent(in) :: n
    integer :: value
    value = n
    if (node(n)%kind /= e_name) return
    if (symbol(node(n)%symbol)%kind /= s_constant .or. symbol(node(n)%symbol)%start == 0) return
    value = structure_of(symbol(node(n)%symbol)%start)
  end function structure_of

  recursive subroutine find_simple_structure(n, type, answer)
    integer, intent(in) :: n, type
    logical, intent(out) :: answer
    integer :: component(limit)
    integer :: count, i, s, value
    answer = .false.
    if (node(n)%kind /= e_structure) return
    s = types(type)%symbol
    if (node(n)%symbol /= s .or. symbol(s)%parent > 0 .or. symbol(s)%is_fixed) return
    count = 0
    call list_components(s, component, count)
    do i = 1, count
      s = component(i)
      value = value_of_component(n, s, i)
      if (value == 0) then
        answer = .true.
      else if (is_box(s) .or. symbol(s)%is_procedure) then
        answer = types(node(value)%type)%base == b_nothing
      else
        answer = symbol(s)%rank == 0 .or. node(value)%rank == 0 .or. node(value)%kind == e_constructor
        if (answer) call find_simple_start(value, symbol(s)%type, answer)
      end if
      if (.not. answer) return
    end do
    answer = .true.
  end subroutine find_simple_structure

  function value_of_component(n, s, number) result(value)        ! t(1, b = 2). 0: not given
    integer, intent(in) :: n, s, number
    integer :: value, a, i
    value = 0
    i = 0
    a = node(node(n)%child)%next
    do while (a > 0)
      i = i + 1
      if (node(a)%kind == e_named) then
        if (token(node(a)%token)%value == symbol(s)%name) value = node(a)%child
      else if (i == number) then
        value = a
      end if
      a = node(a)%next
    end do
  end function value_of_component

  subroutine find_plain_real(n, answer)              ! is the value of a real or integer expression known here?
    integer, intent(in) :: n
    logical, intent(out) :: answer
    integer(int64) :: value
    if (types(node(n)%type)%base == b_integer) then
      call find_value(n, value, answer)
      return
    end if
    answer = node(n)%kind == e_literal .and. types(node(n)%type)%base == b_real
    if (answer .or. types(node(n)%type)%base /= b_real) return
    call find_known_number(n, last_x, last_y, answer)
    last_number = 0
    if (answer) last_number = n
  end subroutine find_plain_real

  subroutine find_exact(n, x)                        ! the value of a plain one
    integer, intent(in) :: n
    type(exact_number), intent(out) :: x
    type(exact_number) :: y
    logical :: is_known
    if (n == last_number) then                       ! find_plain_real has just been asked
      x = last_x
      last_number = 0
      return
    end if
    call find_number(n, x, y, is_known)
  end subroutine find_exact

  subroutine find_real(n, kind, bits)                ! of a plain one, as the kind of the variable
    integer, intent(in) :: n, kind
    integer(int64), intent(out) :: bits
    type(exact_number) :: x
    integer(int64) :: double, rest
    integer :: first, last, behind
    if (kind > 2 .and. node(n)%kind == e_literal .and. types(node(n)%type)%base == b_real .and. &
        types(node(n)%type)%kind == kind) then
      first = token(node(n)%token)%place
      last = first + token(node(n)%token)%length - 1
      call read_decimal(source_text%c, first, last, double, behind)
      bits = double
      if (kind == 8) return
      rest = iand(double, 536870911_int64)
      call real_to_single(double, bits)
      if (rest /= 268435456 .and. ishft(double, -52) > 896) return           ! not rounded twice from the middle
    end if
    call find_exact(n, x)
    call pack_number(x, kind, bits, rest)
  end subroutine find_real

  subroutine find_complex(n, kind, real_bits, imaginary_bits, is_known)
    integer, intent(in) :: n, kind
    integer(int64), intent(out) :: real_bits, imaginary_bits
    logical, intent(out) :: is_known
    type(exact_number) :: x, y
    integer(int64) :: rest
    call find_known_number(n, x, y, is_known)
    if (.not. is_known) return
    call pack_number(x, kind, real_bits, rest)
    call pack_number(y, kind, imaginary_bits, rest)
  end subroutine find_complex

  subroutine find_wide_complex(n, word, is_known)    ! of kind 16
    integer, intent(in) :: n
    integer(int64), intent(out) :: word(:)
    logical, intent(out) :: is_known
    type(exact_number) :: x, y
    integer(int64) :: first, second
    call find_known_number(n, x, y, is_known)
    if (.not. is_known) return
    call pack_number(x, 16, first, second)
    word(1) = first
    word(2) = second
    call pack_number(y, 16, first, second)
    word(3) = first
    word(4) = second
  end subroutine find_wide_complex

  subroutine widen(single, double)                   ! bits of a real number with 32 bits to those with 64
    integer(int64), intent(in) :: single
    integer(int64), intent(out) :: double
    integer(int64) :: exponent, fraction, sign
    sign = ishft(iand(ishft(single, -31), 1_int64), 63)
    exponent = iand(ishft(single, -23), 255_int64)
    fraction = iand(single, 8388607_int64)
    if (exponent == 0 .and. fraction /= 0) then
      exponent = 1
      do while (fraction < 8388608)
        fraction = 2*fraction
        exponent = exponent - 1
      end do
      fraction = fraction - 8388608
    else if (exponent == 0) then
      double = sign
      return
    end if
    if (exponent == 255) exponent = 2047 - 896
    double = ior(sign, ior(ishft(exponent + 896, 52), ishft(fraction, 29)))
  end subroutine widen

  subroutine write_start(s, is_complete)             ! the data of a saved variable or constant
    integer, intent(in) :: s
    logical, intent(out) :: is_complete              ! otherwise a value has to be calculated when the program starts
    call open_image()
    is_complete = .true.
    call put_variable(0, s, symbol(s)%start, is_complete)
    if (is_complete .and. symbol(s)%kind == s_constant) call keep_image()
    call write_image(int(symbol(s)%place), variable_bytes(s), alignment_of_data(s))
  end subroutine write_start

  function alignment_of_data(s) result(alignment)    ! 8, or more with the directive allocate
    integer, intent(in) :: s
    integer :: alignment
    integer(int64) :: value
    logical :: is_known
    alignment = 8
    if (symbol(s)%alignment == 0) return
    call find_value(symbol(s)%alignment, value, is_known)
    if (is_known) alignment = max(alignment, int(value))
  end function alignment_of_data

  recursive subroutine put_variable(place, s, start, is_complete)          ! start: its value, 0: none
    integer, intent(in) :: place, s, start
    logical, intent(inout) :: is_complete
    integer(int64) :: i, bytes, low, high
    integer :: value, unit
    logical :: is_simple
    value = start
    if (is_kind_list(s)) then                        ! two digits for each element
      bytes = symbol(s)%value
      do i = 0, symbol(s)%elements - 1
        call put_number(place + int(i*bytes_of(symbol(s)%type)), int(bytes_of(symbol(s)%type)), mod(bytes, 100_int64))
        bytes = bytes/100
      end do
      return
    end if
    if (is_box(s) .or. symbol(s)%is_procedure) then
      if (is_box(s) .and. .not. is_short_box(s)) then
        call put_number(place + d_length, 8, max(bytes_of(symbol(s)%type), 0_int64))
        call put_number(place + d_version, 4, 1_int64)
        call put_number(place + d_rank, 4, int(symbol(s)%rank, int64))
        if (types(symbol(s)%type)%is_class .and. types(symbol(s)%type)%base == b_derived .and. symbol(s)%rank >= 0 .and. &
            symbol(s)%is_pointer) call put_table(place + dimension_place(symbol(s)%rank + 1, 0), symbol(s)%type)
      end if
      if (value > 0) then
        if (.not. is_null(value)) call put_target(place, s, value, is_complete)
      end if
      return
    end if
    if (symbol(s)%elements > 0 .and. bytes_of(symbol(s)%type) < 0) then
      is_complete = .false.
      return
    end if
    if (value > 0) then
      if (source_behind(value, int(symbol(s)%elements, int64)) > 0) value = source_behind(value, int(symbol(s)%elements, int64))
      call find_simple_start(value, symbol(s)%type, is_simple)
      if (.not. is_simple) then
        call put_calculated(place, s, value, is_complete)
        return
      end if
      if (converted_behind(value) > 0) value = converted_behind(value)
      if (node(value)%kind == e_constructor) then
        i = place
        call put_elements(i, symbol(s)%type, value, is_complete)
        return
      end if
    end if
    bytes = bytes_of(symbol(s)%type)
    if (value == 0) call find_unset(s, unit, low, high)
    if (value == 0 .and. unit > 0 .and. (low /= 0 .or. high /= 0)) then
      if (symbol(s)%kind == s_component .and. .not. fills_types) return
      do i = 0, symbol(s)%elements*bytes/unit - 1
        call put_number(place + int(i)*unit, min(unit, 8), low)
        if (unit > 8) call put_number(place + int(i)*unit + 8, unit - 8, high)
      end do
      return
    end if
    if (value == 0 .and. .not. has_start(symbol(s)%type)) return
    do i = 0, symbol(s)%elements - 1
      if (value == 0) then
        call put_components_image(place + int(i*bytes), symbol(s)%type, is_complete)
      else
        if (i == 0) call put_value(place, symbol(s)%type, value, is_complete)
        if (i == 0 .and. types(symbol(s)%type)%base == b_derived) cycle
        if (types(symbol(s)%type)%base == b_derived) then
          call put_value(place + int(i*bytes), symbol(s)%type, value, is_complete)
        else if (i == 0) then
          if (is_zero_in_image(place, int(bytes))) return             ! bytes that nothing sets are zero, however many there are
        else
          call repeat_in_image(place, place + int(i*bytes), int(bytes))
        end if
      end if
    end do
  end subroutine put_variable

  ! sin(x) of a constant array x and the like, element by element. For a long array the program does it when it starts, because
  ! here the time grows with the square of the length
  recursive subroutine put_calculated(place, s, n, is_complete)
    integer, intent(in) :: place, s, n
    logical, intent(inout) :: is_complete
    integer, parameter :: longest = 2000
    type(exact_number) :: x, y
    integer(int64) :: i
    integer :: kind, bytes, at
    logical :: is_known
    is_known = (types(symbol(s)%type)%base == b_real .or. types(symbol(s)%type)%base == b_complex) .and. node(n)%rank > 0 .and. &
               symbol(s)%elements <= longest
    kind = types(symbol(s)%type)%kind
    bytes = bytes_of_kind(kind)
    at = place
    do i = 0, symbol(s)%elements - 1
      if (is_known) call find_number_behind(n, i, x, y, is_known)
      if (.not. is_known) exit
      call put_exact(at, kind, x)
      at = at + bytes
      if (types(symbol(s)%type)%base == b_real) cycle
      call put_exact(at, kind, y)
      at = at + bytes
    end do
    if (.not. is_known) is_complete = .false.
  end subroutine put_calculated

  function is_null(n) result(answer)                 ! null(). The name of a procedure has no type
    integer, intent(in) :: n
    logical :: answer
    answer = .false.
    if (node(n)%type > 0) answer = types(node(n)%type)%base == b_nothing
  end function is_null

  function has_given_length(s) result(answer)        ! an allocatable text whose declaration has a length that is not constant
    integer, intent(in) :: s
    logical :: answer
    answer = is_text(s) .and. symbol(s)%length > 0
    if (answer) answer = bytes_of(symbol(s)%type) < 0
  end function has_given_length

  function has_simple_start(s) result(answer)        ! the first value of a component is data
    integer, intent(in) :: s
    logical :: answer
    integer :: value
    if (symbol(s)%is_pointer .or. symbol(s)%is_procedure .or. symbol(s)%is_allocatable) then
      answer = has_simple_target(s)
    else
      value = source_behind(symbol(s)%start, int(symbol(s)%elements, int64))           ! as in put_variable
      if (value == 0) value = symbol(s)%start
      call find_simple_start(value, symbol(s)%type, answer)
    end if
  end function has_simple_start

  function has_simple_target(s) result(answer)       ! what put_target can write into the data
    integer, intent(in) :: s
    logical :: answer
    integer :: n, target
    integer(int64) :: offset
    n = symbol(s)%start
    answer = is_null(n)
    if (answer) return
    if (symbol(s)%is_procedure) then
      if (node(n)%kind /= e_name) return
      target = node(n)%symbol
      if (symbol(target)%kind == s_generic) target = symbol(target)%result
      if (target > 0) answer = is_procedure_kind(target)
      if (answer) answer = .not. is_internal(target) .and. .not. symbol(target)%is_external
      return
    end if
    if (symbol(s)%is_pointer) call find_place(n, target, offset, answer)
    if (answer) answer = symbol(target)%is_saved .and. .not. is_box(target) .and. .not. types(symbol(s)%type)%is_class
    if (answer .and. node(n)%rank > 0) answer = node(n)%kind == e_name
  end function has_simple_target

  subroutine put_target(place, s, n, is_complete)    ! of a pointer: the address of saved data or of a procedure
    integer, intent(in) :: place, s, n
    logical, intent(inout) :: is_complete
    integer :: target, name, k
    integer(int64) :: offset, bytes, lower, extent
    logical :: is_known
    is_known = .false.
    if (symbol(s)%is_procedure) then
      if (node(n)%kind == e_name) then
        target = node(n)%symbol
        if (symbol(target)%kind == s_generic) target = symbol(target)%result
        if (target > 0) is_known = is_procedure_kind(target)
        if (is_known) is_known = .not. is_internal(target) .and. .not. symbol(target)%is_external
      end if
      if (.not. is_known) then
        is_complete = .false.
        return
      end if
      name = int(symbol(target)%place)
      if (needs_adapter(target)) call want_adapter(target, name)
      call put_address_in_image(place, name, 0_int64, o_procedure_address)
      if (symbol(s)%kind /= s_component) call put_number(place + 8, 8, 0_int64)
      return
    end if
    if (symbol(s)%is_pointer) call find_place(n, target, offset, is_known)
    if (is_known) is_known = symbol(target)%is_saved .and. .not. is_box(target) .and. .not. types(symbol(s)%type)%is_class
    if (is_known .and. node(n)%rank > 0) is_known = node(n)%kind == e_name
    if (.not. is_known) then
      is_complete = .false.
      return
    end if
    name = int(symbol(target)%place)
    if (storage(target)%group > 0) then
      name = group(storage(target)%group)%name
      offset = offset + storage(target)%offset
    end if
    call put_address_in_image(place + d_address, name, offset, o_address)
    if (is_short_box(s)) return
    bytes = bytes_of(node(n)%type)
    call put_number(place + d_length, 8, bytes)
    do k = 1, node(n)%rank
      call find_bounds_of(target, k, lower, extent)
      call put_number(place + dimension_place(k, d_lower), 8, lower)
      call put_number(place + dimension_place(k, d_extent), 8, extent)
      call put_number(place + dimension_place(k, d_stride), 8, bytes)
      bytes = bytes*extent
    end do
  end subroutine put_target

  subroutine name_adapter(s, name)
    integer, intent(in) :: s
    integer, intent(out) :: name
    if (is_shared_adapter(s)) call put_owner_name(s, '..adapt', name)
    if (.not. is_shared_adapter(s)) call name_of_text('.adapt.', symbol(s)%name, s, name)
  end subroutine name_adapter

  function is_shared_adapter(s) result(answer)       ! pointers to the procedure from all object files have the same address
    integer, intent(in) :: s
    logical :: answer
    answer = .false.
    if (makes_objects) answer = is_in_module(s)
  end function is_shared_adapter

  subroutine want_adapter(s, name)
    integer, intent(in) :: s
    integer, intent(out) :: name
    call name_adapter(s, name)
    if (wanted_count == wanted_limit) call reject(symbol(s)%token, 'too many procedures in initial values')
    wanted_count = wanted_count + 1
    wanted(wanted_count) = s
    wanted_name(wanted_count) = name
  end subroutine want_adapter

  subroutine put_table(place, type)                  ! the address of the table of a type
    integer, intent(in) :: place, type
    integer :: s, name, i
    s = types(type)%symbol
    if (makes_objects .and. is_same_everywhere(type)) then
      call name_of_type('.table.', type, s, name)
    else
      call name_of_text('.table.', symbol(s)%name, s, name)
    end if
    call put_address_in_image(place, name, 0_int64, o_address)
    do i = 1, wanted_count
      if (wanted_name(i) == name) return
    end do
    if (wanted_count == wanted_limit) call reject(symbol(s)%token, 'too many types in initial values')
    wanted_count = wanted_count + 1
    wanted(wanted_count) = -type
    wanted_name(wanted_count) = name
  end subroutine put_table

  recursive subroutine put_elements(place, type, n, is_complete)           ! of a constructor. place: also behind them
    integer(int64), intent(inout) :: place
    integer, intent(in) :: type, n
    logical, intent(inout) :: is_complete
    integer :: a
    a = first_element(n)
    do while (a > 0)
      if (constant_behind(a) > 0) then
        call put_elements(place, type, constant_behind(a), is_complete)
      else
        call put_value(int(place), type, a, is_complete)
        place = place + bytes_of(type)
      end if
      a = node(a)%next
    end do
  end subroutine put_elements

  recursive subroutine put_components_image(place, type, is_complete)        ! into the open image
    integer, intent(in) :: place, type
    logical, intent(inout) :: is_complete
    integer :: e
    if (needs_start_code(type)) is_complete = .false.
    e = scope(symbol(types(type)%symbol)%inner)%first
    do while (e /= 0)
      if (symbol(entry(e)%symbol)%kind == s_component) &
        call put_variable(place + int(symbol(entry(e)%symbol)%place), entry(e)%symbol, symbol(entry(e)%symbol)%start, &
                          is_complete)
      e = entry(e)%next
    end do
  end subroutine put_components_image

  recursive subroutine put_structure(place, n, is_complete)
    integer, intent(in) :: place, n
    logical, intent(inout) :: is_complete
    integer :: component(limit)
    integer :: count, i, s, value
    count = 0
    call list_components(node(n)%symbol, component, count)
    do i = 1, count
      s = component(i)
      value = value_of_component(n, s, i)
      if (value == 0) value = symbol(s)%start
      call put_variable(place + int(symbol(s)%place), s, value, is_complete)
    end do
  end subroutine put_structure

  recursive subroutine put_plain_text(place, length, n, count)             ! count: its characters so far. What is too long is cut
    integer, intent(in) :: place, length, n
    integer, intent(inout) :: count
    integer :: at, code, kind
    integer(int64) :: value
    logical :: is_known
    kind = types(node(n)%type)%kind
    if (is_character_of_code(n)) then
      call find_value(part(n, 2), value, is_known)
      if (count < length) call put_number(place + kind*count, kind, value)
      count = count + 1
      return
    else if (node(n)%kind /= e_literal) then
      call put_plain_text(place, length, node(n)%child, count)
      if (node(n)%kind == e_binary) call put_plain_text(place, length, node(node(n)%child)%next, count)
      return
    end if
    at = 0
    do while (count < length)
      call next_character(node(n)%token, kind, at, code)
      if (at == 0) return
      call put_number(place + kind*count, kind, int(code, int64))
      count = count + 1
    end do
  end subroutine put_plain_text

  recursive subroutine put_value(place, type, n, is_complete)
    integer, intent(in) :: place, type, n
    logical, intent(inout) :: is_complete
    integer :: k
    integer(int64) :: value
    type(wide_number) :: x
    type(exact_number) :: real_part, imaginary_part
    integer(int64) :: high
    logical :: is_known
    integer :: i, at
    if (is_long_pattern(n) .and. bytes_of(type) == 16) then
      call put_pattern(place, 16, n)
      return
    else if (is_text_pattern(n)) then
      call put_pattern(place, int(bytes_of(type)), n)
      return
    end if
    select case (types(type)%base)
    case (b_character)
      at = 0
      call put_plain_text(place, types(type)%length, n, at)
      do i = at, types(type)%length - 1
        call put_number(place + types(type)%kind*i, types(type)%kind, 32_int64)
      end do
    case (b_real)
      call put_real(place, types(type)%kind, n)
    case (b_complex)
      if (node(n)%kind == e_complex) then
        call put_real(place, types(type)%kind, node(n)%child)
        call put_real(place + bytes_of_kind(types(type)%kind), types(type)%kind, node(node(n)%child)%next)
      else
        call find_number(n, real_part, imaginary_part, is_known)
        call put_exact(place, types(type)%kind, real_part)
        call put_exact(place + bytes_of_kind(types(type)%kind), types(type)%kind, imaginary_part)
      end if
    case (b_derived)
      call put_structure(place, structure_of(n), is_complete)
    case default
      call find_value(n, value, is_known)
      high = ishft(value, -63)*(-1)
      if (.not. is_known .and. types(type)%kind == 16 .and. node(n)%kind == e_literal) then
        call read_digits(n, x)
        call integer_of_number(x, high, value)
        k = token(node(n)%token)%place + token(node(n)%token)%length - 1
        if (high == 9223372036854775807_int64 .and. value == -1 .and. source_text%c(k) == '8') then         ! 2**127, for its negative value
          high = ishft(1_int64, 63)
          value = 0
        end if
        is_known = .true.
      end if
      if (.not. is_known) call reject(node(n)%token, 'has to be constant')
      call put_number(place, min(types(type)%kind, 8), value)
      if (types(type)%kind == 16) call put_number(place + 8, 8, high)
    end select
  end subroutine put_value

  subroutine put_pattern(place, bytes, n)
    integer, intent(in) :: place, bytes, n
    integer(int64) :: high, low
    call get_long_bits(node(n)%token, high, low)
    call put_number(place, min(bytes, 8), low)
    if (bytes > 8) call put_number(place + 8, min(bytes - 8, 8), high)
  end subroutine put_pattern

  function is_long_pattern(n) result(answer)         ! z'ff'
    integer, intent(in) :: n
    logical :: answer
    answer = .false.
    if (node(n)%kind /= e_literal) return
    answer = types(node(n)%type)%base == b_typeless
  end function is_long_pattern

  function is_text_pattern(n) result(answer)         ! 4habcd or z'ff' as a number of a known type
    integer, intent(in) :: n
    logical :: answer
    answer = .false.
    if (node(n)%kind /= e_literal) return
    if (types(node(n)%type)%base >= b_logical) return
    answer = token(node(n)%token)%kind == k_text .or. token(node(n)%token)%kind == k_hollerith .or. &
             token(node(n)%token)%kind == k_boz
  end function is_text_pattern

  subroutine put_real(place, kind, n)
    integer, intent(in) :: place, kind, n
    integer(int64) :: first
    type(exact_number) :: x
    if (kind <= 8) then
      call find_real(n, kind, first)
      call put_number(place, kind, first)
    else
      call find_exact(n, x)
      call put_exact(place, kind, x)
    end if
  end subroutine put_real

  subroutine put_exact(place, kind, x)
    integer, intent(in) :: place, kind
    type(exact_number), intent(in) :: x
    integer(int64) :: first, second
    call pack_number(x, kind, first, second)
    call put_number(place, min(kind, 8), first)
    if (kind > 8) call put_number(place + 8, 8, second)
  end subroutine put_exact

  subroutine read_digits(n, x)                       ! of a literal number
    integer, intent(in) :: n
    type(wide_number), intent(out) :: x
    integer :: behind, first
    first = token(node(n)%token)%place
    call read_wide(source_text%c, first, first + token(node(n)%token)%length - 1, x, behind)
  end subroutine read_digits

  subroutine put_number(place, count, value)
    integer, intent(in) :: place, count
    integer(int64), intent(in) :: value
    integer :: i
    do i = 1, count
      call put_byte_in_image(place + i - 1, int(iand(ishft(value, 8 - 8*i), 255_int64)))
    end do
  end subroutine put_number

  subroutine write_literal(n, name)                  ! a text or a real number
    integer, intent(in) :: n
    integer, intent(out) :: name
    logical :: is_complete
    call new_name(name)
    call open_image()
    is_complete = .true.
    call put_value(0, node(n)%type, n, is_complete)
    call write_image(name, bytes_of(node(n)%type), alignment_of(node(n)%type))
  end subroutine write_literal

  subroutine write_long_pattern(n, name)             ! a pattern of 128 bits
    integer, intent(in) :: n
    integer, intent(out) :: name
    call new_name(name)
    call open_image()
    call put_pattern(0, 16, n)
    call write_image(name, 16_int64, 8)
  end subroutine write_long_pattern

  function constant_text(n) result(value)            ! the literal behind a text that is known here, 0: something else
    integer, intent(in) :: n
    integer :: value, steps
    value = n
    do steps = 1, 10                                 ! names of names
      if (node(value)%kind == e_literal) return
      if (node(value)%kind /= e_name .or. node(value)%rank > 0) exit
      if (symbol(node(value)%symbol)%kind /= s_constant .or. symbol(node(value)%symbol)%start == 0) exit
      if (types(node(symbol(node(value)%symbol)%start)%type)%length /= types(node(value)%type)%length) exit
      value = symbol(node(value)%symbol)%start
    end do
    value = 0
  end function constant_text

  subroutine write_letter_set(n, name)               ! data with one bit for each letter that is in a literal of kind 1
    integer, intent(in) :: n
    integer, intent(out) :: name
    integer :: at, letter, i, set(32)
    do i = 1, 32
      set(i) = 0
    end do
    at = 0
    do
      call next_character(node(n)%token, 1, at, letter)
      if (at == 0) exit
      i = 1 + letter/8
      set(i) = ior(set(i), ishft(1, iand(letter, 7)))
    end do
    call new_name(name)
    call open_image()
    do i = 1, 32
      call put_byte_in_image(i - 1, (set(i)))
    end do
    call write_image(name, 32_int64, 8)
  end subroutine write_letter_set

  subroutine write_message(text, name)               ! data with a text of the compiler
    character(len=*), intent(in) :: text
    integer, intent(out) :: name
    integer :: i
    call new_name(name)
    call open_image()
    do i = 1, len(text)
      call put_byte_in_image(i - 1, ichar(text(i:i)))
    end do
    call write_image(name, int(len(text), int64), 1)
  end subroutine write_message

  subroutine write_spelling(word, name, length)      ! data with a name of the program
    integer, intent(in) :: word
    integer, intent(out) :: name
    integer(int64), intent(out) :: length
    integer :: i, first
    call new_name(name)
    call open_image()
    first = spelling%first(word)
    length = spelling%first(word + 1) - first
    do i = 0, int(length) - 1
      call put_byte_in_image(i, ichar(spelling%text%c(first + i)))
    end do
    call write_image(name, length, 1)
  end subroutine write_spelling

  subroutine write_format(t, name, length)           ! data with the text behind the word format
    integer, intent(in) :: t
    integer, intent(out) :: name
    integer(int64), intent(out) :: length
    integer :: count
    call new_name(name)
    call read_format_text(t, count)
    length = count
    call write_image(name, length, 1)
    call check_format_text(t, count, .false.)
  end subroutine write_format

  subroutine check_format_statement(t)               ! perhaps no statement uses it
    integer, intent(in) :: t
    integer :: count
    call read_format_text(t, count)
    call check_format_text(t, count, .false.)
  end subroutine check_format_statement

  subroutine read_format_text(t, count)              ! into the image, and its beginning into format_text
    integer, intent(in) :: t
    integer, intent(out) :: count
    integer :: i, k, last, byte
    character(len=1) :: quote                        ! of the text at i, blank: none
    call open_image()
    count = 0
    quote = ' '
    i = token(t)%place
    last = i + token(t)%length - 1
    do while (i <= last)
      if (quote == ' ' .and. source_text%c(i) == '&') then
        call skip_continuation(source_text, i)
        cycle
      end if
      if (source_text%c(i) == '&') then              ! perhaps the end of the line
        k = i + 1
        do while (source_text%c(k) == ' ' .or. source_text%c(k) == achar(13))
          k = k + 1
        end do
        if (source_text%c(k) == achar(10)) then
          do while (source_text%c(k) == ' ' .or. source_text%c(k) == achar(10) .or. source_text%c(k) == achar(13))
            k = k + 1
          end do
          i = k
          if (source_text%c(i) == '&') i = i + 1
        end if
      end if
      if (quote == ' ') then
        if (source_text%c(i) == '''' .or. source_text%c(i) == '"') quote = source_text%c(i)
      else if (source_text%c(i) == quote) then
        quote = ' '
      end if
      byte = ichar(source_text%c(i))
      if (has_escapes .and. byte == 92) call read_escape(i, byte)
      call put_byte_in_image(count, byte)
      count = count + 1
      if (count <= len(format_text)) format_text(count:count) = source_text%c(i)
      if (count == bad_character) bad_place = i
      i = i + 1
    end do
  end subroutine read_format_text

  subroutine check_format_text(t, count, is_input)
    integer, intent(in) :: t, count                  ! characters in format_text
    logical, intent(in) :: is_input
    integer :: place, again
    character(len=60) :: message
    if (count > len(format_text)) return
    call check_format(format_text(1:count), .true., has_old_formats, place, message)
    if (place > 0) then
      if (token(t)%kind == k_format) then            ! the message names the line in a format of several lines
        bad_character = place
        bad_place = token(t)%place
        call read_format_text(t, again)
        token(t)%length = token(t)%place + token(t)%length - bad_place
        token(t)%place = bad_place
      end if
      call reject(t, message(1:len_trim(message)))
    end if
    if (is_input .and. (found(form_width) .or. found(form_general))) call reject(t, 'a width of zero is only possible for output')
    if (found(form_text)) call reject(t, 'the width of a text cannot be zero')
    if (found(form_empty)) call reject(t, 'nothing between two parentheses of the format')
    if (found(form_general_exponent)) call reject(t, 'g0 cannot have an exponent')
    if (found(form_general_digits) .and. .not. has_old_formats) call reject(t, 'g needs the number of digits')
    if (found(form_defined) .or. found(form_mode)) call need_standard(t, 2003, 'dt, dc and dp in formats')
    if (found(form_general)) call need_standard(t, 2008, 'g0 in formats')
    if (found(form_real) .or. found(form_exponent)) call need_standard(t, 2018, 'widths of zero for e and d in formats')
    if (found(form_logical)) call need_extension(t, 'a width of zero for logical values')
    if (found(form_count)) call need_extension(t, 'x without a number in front')
    if (found(form_comma)) call need_extension(t, 'a comma is missing in the format')
    if (found(form_dollar)) call need_extension(t, '$ in formats')
    if (found(form_hollerith)) call need_extension(t, 'h in formats, deleted in Fortran 95')
  end subroutine check_format_text

  function has_lower_bound(n) result(answer)         ! in a dimension
    integer, intent(in) :: n
    logical :: answer
    integer :: bound
    answer = .false.
    bound = node(n)%child
    if (bound == 0) return
    if (node(n)%kind == r_explicit_shape_spec) then
      answer = node(bound)%next > 0
    else
      answer = node(bound)%kind == r_lower_bound
    end if
  end function has_lower_bound

  function starts_at_one(s, k) result(answer)        ! dimension k of an array whose declaration says all but the end of the last one
    integer, intent(in) :: s, k
    logical :: answer
    integer :: n, i
    answer = .false.
    if (symbol(s)%shape /= a_explicit .and. symbol(s)%shape /= a_assumed_size) return
    if (symbol(s)%is_pointer .or. symbol(s)%is_allocatable .or. symbol(s)%bounds == 0) return
    n = node(symbol(s)%bounds)%child
    if (node(symbol(s)%bounds)%kind == r_assumed_implied_spec) n = symbol(s)%bounds            ! a(*), a(0:*)
    i = 0
    do while (n > 0)
      if (node(n)%kind /= 0) i = i + 1
      if (i == k .and. node(n)%kind /= 0) exit
      n = node(n)%next
    end do
    if (n > 0) answer = .not. has_lower_bound(n)
  end function starts_at_one

end module fortran_layout
