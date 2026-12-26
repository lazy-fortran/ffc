! Types of C (N1570, 6.2.5 and 6.7.2). Each is a record known by its number. The ones without parts stand first.
module c_types
  use, intrinsic :: iso_fortran_env, only: int64
  use ir, only: t_none, t_i8, t_i16, t_i32, t_i64, t_u8, t_u16, t_u32, t_u64, t_f32, t_f64
  use c_tokens, only: stop_with
  implicit none
  private
  public :: c_type, types, open_types, pointer_to, array_of, new_type, add_member, close_record, member, members, &
            find_member, add_parameter, parameter_types, is_integer, is_arithmetic, is_scalar, is_record, is_pointer, &
            is_unsigned, promoted, common_type, same_type, stack_type, member_limit
  public :: c_void, c_bool, c_char, c_i8, c_i16, c_i32, c_i64, c_u8, c_u16, c_u32, c_u64, c_f32, c_f64, c_long64, c_ulong64
  public :: g_void, g_integer, g_real, g_pointer, g_array, g_function, g_struct, g_union

  integer, parameter :: g_void = 1, g_integer = 2, g_real = 3, g_pointer = 4, g_array = 5, g_function = 6
  integer, parameter :: g_struct = 7, g_union = 8
  ! char is signed. long and long long differ only in their name
  integer, parameter :: c_void = 1, c_bool = 2, c_char = 3, c_i8 = 4, c_i16 = 5, c_i32 = 6, c_i64 = 7, c_u8 = 8, c_u16 = 9
  integer, parameter :: c_u32 = 10, c_u64 = 11, c_f32 = 12, c_f64 = 13, c_long64 = 14, c_ulong64 = 15

  type :: c_type
    integer :: group                   ! g_...
    integer :: on_stack                ! type of the intermediate representation for its values
    integer :: base                    ! what a pointer points to, element of an array, result of a function
    integer :: pointer                 ! the pointer to this type, 0 if not yet needed
    integer(int64) :: bytes            ! -1: not known
    integer :: alignment
    integer(int64) :: count            ! elements of an array, -1: not known
    integer :: first                   ! member or parameter
    integer :: last
    integer :: bits                    ! of the members placed so far
    logical :: open_end                ! function with ... or without a list of parameters
    logical :: listed                  ! function with a list of parameters
  end type c_type

  type :: c_member
    integer :: name                    ! 0: a struct or union without a name
    integer :: type
    integer(int64) :: offset
    integer :: bit                     ! first bit in its unit
    integer :: width                   ! 0: no bit-field
    integer :: next
  end type c_member

  integer, parameter :: type_limit = 100000, member_limit = 200000, parameter_limit = 200000
  type(c_type) :: types(type_limit)
  integer :: type_total
  type(c_member) :: member(member_limit)
  integer :: members
  integer :: parameter_types(parameter_limit), parameters

contains

  subroutine open_types()
    type_total = 0
    members = 0
    parameters = 0
    call enter_simple(g_void, t_none, 1)
    call enter_simple(g_integer, t_u8, 1)            ! _Bool, see convert in c_tree.f90
    call enter_simple(g_integer, t_i8, 1)
    call enter_simple(g_integer, t_i8, 1)
    call enter_simple(g_integer, t_i16, 2)
    call enter_simple(g_integer, t_i32, 4)
    call enter_simple(g_integer, t_i64, 8)
    call enter_simple(g_integer, t_u8, 1)
    call enter_simple(g_integer, t_u16, 2)
    call enter_simple(g_integer, t_u32, 4)
    call enter_simple(g_integer, t_u64, 8)
    call enter_simple(g_real, t_f32, 4)
    call enter_simple(g_real, t_f64, 8)              ! also long double
    call enter_simple(g_integer, t_i64, 8)
    call enter_simple(g_integer, t_u64, 8)
  end subroutine open_types

  subroutine enter_simple(group, on_stack, bytes)
    integer, intent(in) :: group, on_stack, bytes
    integer :: t
    call new_type(group, 0, t)
    types(t)%on_stack = on_stack
    types(t)%bytes = bytes
    types(t)%alignment = bytes
  end subroutine enter_simple

  subroutine new_type(group, base, t)
    integer, intent(in) :: group, base
    integer, intent(out) :: t
    if (type_total == type_limit) call stop_with('too many types')
    type_total = type_total + 1
    t = type_total
    types(t)%group = group
    types(t)%on_stack = t_u64
    types(t)%base = base
    types(t)%pointer = 0
    types(t)%bytes = -1
    types(t)%alignment = 1
    types(t)%count = -1
    types(t)%first = 0
    types(t)%last = -1
    types(t)%bits = 0
    types(t)%open_end = .false.
    types(t)%listed = .false.
  end subroutine new_type

  subroutine pointer_to(base, t)
    integer, intent(in) :: base
    integer, intent(out) :: t
    t = types(base)%pointer
    if (t > 0) return
    call new_type(g_pointer, base, t)
    types(t)%bytes = 8
    types(t)%alignment = 8
    types(base)%pointer = t
  end subroutine pointer_to

  subroutine array_of(base, count, t)
    integer, intent(in) :: base
    integer(int64), intent(in) :: count
    integer, intent(out) :: t
    if (types(base)%bytes < 0) call stop_with('array of a type without size')
    call new_type(g_array, base, t)
    types(t)%count = count
    types(t)%alignment = types(base)%alignment
    if (count >= 0) types(t)%bytes = count*types(base)%bytes
  end subroutine array_of

  subroutine add_parameter(t, type)                  ! the parameters of a function follow each other
    integer, intent(in) :: t, type
    if (parameters == parameter_limit) call stop_with('too many parameters')
    parameters = parameters + 1
    parameter_types(parameters) = type
    if (types(t)%first == 0) types(t)%first = parameters
    types(t)%last = parameters
  end subroutine add_parameter

  ! ------ Records. The bits of a struct are counted, as bit-fields can share a unit (System V ABI for x86-64, 3.1.2)

  subroutine add_member(t, name, type, width)        ! width = -1: no bit-field
    integer, intent(in) :: t, name, type, width
    integer :: unit
    if (types(type)%bytes < 0 .and. types(type)%group /= g_array) call stop_with('member without size')
    if (members == member_limit) call stop_with('too many members')
    members = members + 1
    member(members)%name = name
    member(members)%type = type
    member(members)%next = 0
    member(members)%bit = 0
    member(members)%width = max(width, 0)
    member(members)%offset = 0
    if (types(t)%group == g_union) then
      types(t)%bits = max(types(t)%bits, 8*int(max(types(type)%bytes, 0_int64)))
      if (width > 0) types(t)%bits = max(types(t)%bits, width)
    else if (width >= 0) then
      unit = 8*int(types(type)%bytes)
      if (width == 0 .or. mod(types(t)%bits, unit) + width > unit) types(t)%bits = unit*((types(t)%bits + unit - 1)/unit)
      member(members)%offset = int(types(t)%bits/unit)*types(type)%bytes
      member(members)%bit = mod(types(t)%bits, unit)
      types(t)%bits = types(t)%bits + width
    else
      unit = 8*types(type)%alignment
      types(t)%bits = unit*((types(t)%bits + unit - 1)/unit)
      member(members)%offset = types(t)%bits/8
      types(t)%bits = types(t)%bits + 8*int(max(types(type)%bytes, 0_int64))
    end if
    if (width /= 0 .and. (name > 0 .or. width < 0)) types(t)%alignment = max(types(t)%alignment, types(type)%alignment)
    if (types(t)%last > 0) member(types(t)%last)%next = members
    if (types(t)%first == 0) types(t)%first = members
    types(t)%last = members
  end subroutine add_member

  subroutine close_record(t)
    integer, intent(in) :: t
    integer :: unit
    unit = 8*types(t)%alignment
    types(t)%bytes = types(t)%alignment*int((types(t)%bits + unit - 1)/unit, int64)
    if (types(t)%last < 0) types(t)%last = 0
  end subroutine close_record

  recursive subroutine find_member(t, name, m, offset)       ! m = 0 if there is none
    integer, intent(in) :: t, name
    integer, intent(out) :: m
    integer(int64), intent(out) :: offset
    integer :: i
    m = 0
    offset = 0
    i = types(t)%first
    do while (i /= 0)
      if (member(i)%name == name) then
        m = i
        offset = member(i)%offset
        return
      end if
      if (member(i)%name == 0) then
        if (is_record(member(i)%type)) then
          call find_member(member(i)%type, name, m, offset)
          offset = offset + member(i)%offset
          if (m > 0) return
        end if
      end if
      i = member(i)%next
    end do
  end subroutine find_member

  ! ------ Questions

  function is_integer(t) result(r)
    integer, intent(in) :: t
    logical :: r
    r = types(t)%group == g_integer
  end function is_integer

  function is_arithmetic(t) result(r)
    integer, intent(in) :: t
    logical :: r
    r = types(t)%group == g_integer .or. types(t)%group == g_real
  end function is_arithmetic

  function is_pointer(t) result(r)
    integer, intent(in) :: t
    logical :: r
    r = types(t)%group == g_pointer
  end function is_pointer

  function is_scalar(t) result(r)
    integer, intent(in) :: t
    logical :: r
    r = is_arithmetic(t) .or. is_pointer(t)
  end function is_scalar

  function is_record(t) result(r)
    integer, intent(in) :: t
    logical :: r
    r = types(t)%group == g_struct .or. types(t)%group == g_union
  end function is_record

  function stack_type(t) result(s)
    integer, intent(in) :: t
    integer :: s
    s = types(t)%on_stack
  end function stack_type

  function is_unsigned(t) result(r)
    integer, intent(in) :: t
    logical :: r
    r = types(t)%on_stack >= t_u8 .and. types(t)%on_stack <= t_u64
  end function is_unsigned

  function promoted(t) result(r)                     ! 6.3.1.1
    integer, intent(in) :: t
    integer :: r
    r = t
    if (is_integer(t) .and. types(t)%bytes < 4) r = c_i32
  end function promoted

  function common_type(a, b) result(r)               ! 6.3.1.8
    integer, intent(in) :: a, b
    integer :: r, x, y
    x = promoted(a)
    y = promoted(b)
    if (types(x)%group == g_real .or. types(y)%group == g_real) then
      r = c_f32
      if (types(x)%group == g_real .and. types(x)%bytes == 8) r = c_f64
      if (types(y)%group == g_real .and. types(y)%bytes == 8) r = c_f64
    else if (types(x)%bytes /= types(y)%bytes) then
      r = x
      if (types(y)%bytes > types(x)%bytes) r = y
    else
      r = x
      if (is_unsigned(y)) r = y
    end if
  end function common_type

  recursive function same_type(a, b) result(r)
    integer, intent(in) :: a, b
    logical :: r
    r = a == b
    if (r) return
    if (types(a)%group /= types(b)%group) return
    select case (types(a)%group)
    case (g_integer, g_real)
      r = types(a)%on_stack == types(b)%on_stack
    case (g_pointer)
      r = same_type(types(a)%base, types(b)%base)
    case (g_array)
      if (types(a)%count /= types(b)%count .and. types(a)%count >= 0 .and. types(b)%count >= 0) return
      r = same_type(types(a)%base, types(b)%base)
    case (g_function)
      r = same_type(types(a)%base, types(b)%base)
    end select
  end function same_type

end module c_types
