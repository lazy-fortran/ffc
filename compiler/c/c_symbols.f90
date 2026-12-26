! What the names of a C program mean (N1570, 6.2.1 to 6.2.3): symbols of a unit with their scopes, and the objects and functions of the
! whole program, which all units share by their name in the output.
module c_symbols
  use, intrinsic :: iso_fortran_env, only: int64
  use buffers, only: buffer, open_buffer, put_byte_to, put_decimal
  use names, only: enter_name, put_name
  use ir, only: code_list, add_operation, t_none, o_data, o_end_data, o_zeros
  use c_words, only: words
  use c_tokens, only: stop_with, stop_with_name
  implicit none
  private
  public :: c_symbol, symbol, open_symbols, open_scope, close_scope, scope, enter_symbol, symbol_named, tag_named, output_name, &
            own_name, declare_global, define_global, write_tentative, check_defined
  public :: s_type, s_constant, s_object, s_function, s_tag

  integer, parameter :: s_type = 1, s_constant = 2, s_object = 3, s_function = 4, s_tag = 5

  type :: c_symbol
    integer :: name, kind, type, scope
    integer :: older                   ! symbol with the same name that this one hides
    integer :: address                 ! kind of the node with its address, see c_tree.f90
    integer :: output                  ! name in the output
    integer(int64) :: value            ! of a constant, or place of an object
  end type c_symbol

  integer, parameter :: symbol_limit = 400000
  type(c_symbol) :: symbol(symbol_limit)
  integer :: symbol_total, scope
  integer, allocatable :: newest(:), newest_tag(:)   ! symbol of a name, 0: none

  integer, parameter :: global_limit = 200000
  integer :: globals
  integer :: global_name(global_limit), global_state(global_limit), global_alignment(global_limit)
  integer(int64) :: global_bytes(global_limit)
  integer, allocatable :: global_of(:)
  integer, parameter :: g_used = 1, g_tentative = 2, g_defined = 3
  integer :: own_names
  type(buffer) :: line

contains

  subroutine open_symbols()
    allocate (newest(100000), newest_tag(100000), global_of(100000))
    call clear(newest)
    call clear(newest_tag)
    call clear(global_of)
    call open_buffer(line, 1000)
    symbol_total = 0
    scope = 0
    globals = 0
    own_names = 0
  end subroutine open_symbols

  subroutine clear(list)
    integer, intent(out) :: list(:)
    integer :: i
    do i = 1, size(list)
      list(i) = 0
    end do
  end subroutine clear

  subroutine set_entry(list, name, value)
    integer, allocatable, intent(inout) :: list(:)
    integer, intent(in) :: name, value
    integer, allocatable :: larger(:)
    integer :: i
    if (name > size(list)) then
      allocate (larger(2*name))
      call clear(larger)
      do i = 1, size(list)
        larger(i) = list(i)
      end do
      call move_alloc(larger, list)
    end if
    list(name) = value
  end subroutine set_entry

  ! ------ Scopes

  subroutine open_scope()
    scope = scope + 1
  end subroutine open_scope

  subroutine close_scope()                           ! scope 1 is the unit
    do while (symbol_total > 0)
      if (symbol(symbol_total)%scope < scope) exit
      if (symbol(symbol_total)%kind == s_tag) then
        newest_tag(symbol(symbol_total)%name) = symbol(symbol_total)%older
      else
        newest(symbol(symbol_total)%name) = symbol(symbol_total)%older
      end if
      symbol_total = symbol_total - 1
    end do
    scope = scope - 1
  end subroutine close_scope

  subroutine enter_symbol(name, kind, type, s)
    integer, intent(in) :: name, kind, type
    integer, intent(out) :: s
    if (symbol_total == symbol_limit) call stop_with('too many names')
    symbol_total = symbol_total + 1
    s = symbol_total
    symbol(s)%name = name
    symbol(s)%kind = kind
    symbol(s)%type = type
    symbol(s)%scope = scope
    symbol(s)%address = 0
    symbol(s)%output = 0
    symbol(s)%value = 0
    if (kind == s_tag) then
      symbol(s)%older = tag_named(name)
      call set_entry(newest_tag, name, s)
    else
      symbol(s)%older = symbol_named(name)
      call set_entry(newest, name, s)
    end if
  end subroutine enter_symbol

  function symbol_named(name) result(s)
    integer, intent(in) :: name
    integer :: s
    s = 0
    if (name <= size(newest)) s = newest(name)
  end function symbol_named

  function tag_named(name) result(s)
    integer, intent(in) :: name
    integer :: s
    s = 0
    if (name <= size(newest_tag)) s = newest_tag(name)
  end function tag_named

  ! ------ The whole program

  ! A name in the output begins with c_, so that it differs from all others. _ffc_x is the procedure x outside of C
  subroutine output_name(name, n)
    integer, intent(in) :: name
    integer, intent(out) :: n
    integer :: i, first, last
    character(len=5), parameter :: outside = '_ffc_'
    logical :: is_outside
    first = words%first(name)
    last = words%first(name + 1) - 1
    is_outside = last - first >= 5
    do i = 1, 5
      if (is_outside) is_outside = words%text%c(first + i - 1) == outside(i:i)
    end do
    line%length = 0
    if (is_outside) then
      first = first + 5
    else
      call put_byte_to(line, 99)
      call put_byte_to(line, 95)
    end if
    do i = first, last
      call put_byte_to(line, ichar(words%text%c(i)))
    end do
    call enter_name(words, line%c(1:line%length), n)
    if (is_outside) call define_global(n)
  end subroutine output_name

  subroutine own_name(name, n)                       ! of something that only one unit knows
    integer, intent(in) :: name                      ! 0: none
    integer, intent(out) :: n
    own_names = own_names + 1
    line%length = 0
    call put_byte_to(line, 99)
    call put_byte_to(line, 46)
    if (name > 0) call put_name(line, words, name)
    call put_byte_to(line, 46)
    call put_decimal(line, int(own_names, int64))
    call enter_name(words, line%c(1:line%length), n)
  end subroutine own_name

  subroutine find_global(name, g)
    integer, intent(in) :: name
    integer, intent(out) :: g
    g = 0
    if (name <= size(global_of)) g = global_of(name)
    if (g > 0) return
    if (globals == global_limit) call stop_with('too many objects and functions')
    globals = globals + 1
    g = globals
    global_name(g) = name
    global_state(g) = 0
    global_bytes(g) = 0
    global_alignment(g) = 1
    call set_entry(global_of, name, g)
  end subroutine find_global

  subroutine declare_global(name, bytes, alignment)  ! bytes = -1: only used, otherwise int x; without a value (6.9.2)
    integer, intent(in) :: name, alignment
    integer(int64), intent(in) :: bytes
    integer :: g
    call find_global(name, g)
    if (bytes < 0) then
      global_state(g) = max(global_state(g), g_used)
    else
      global_state(g) = max(global_state(g), g_tentative)
      global_bytes(g) = max(global_bytes(g), bytes)
      global_alignment(g) = max(global_alignment(g), alignment)
    end if
  end subroutine declare_global

  subroutine define_global(name)
    integer, intent(in) :: name
    integer :: g
    call find_global(name, g)
    if (global_state(g) == g_defined) then           ! procedures outside of C are announced with every declaration
      if (words%text%c(words%first(name)) == 'c' .and. words%text%c(words%first(name) + 1) == '_') &
        call stop_with_name('defined twice:', name)
    end if
    global_state(g) = g_defined
  end subroutine define_global

  subroutine write_tentative(list)                   ! the objects that got no value anywhere
    type(code_list), intent(inout) :: list
    integer :: g
    do g = 1, globals
      if (global_state(g) /= g_tentative) cycle
      call add_operation(list, o_data, t_none, global_name(g), int(global_alignment(g), int64))
      call add_operation(list, o_zeros, t_none, 0, max(global_bytes(g), 1_int64))
      call add_operation(list, o_end_data, t_none, 0, 0_int64)
      global_state(g) = g_defined
    end do
  end subroutine write_tentative

  subroutine check_defined()
    external :: put_error_byte
    integer :: g, i, missing
    missing = 0
    do g = 1, globals
      if (global_state(g) /= g_used) cycle
      missing = missing + 1
      do i = words%first(global_name(g)) + 2, words%first(global_name(g) + 1) - 1
        call put_error_byte(ichar(words%text%c(i)))
      end do
      call put_error_byte(10)
    end do
    if (missing > 0) call stop_with('these names are used but not defined')
  end subroutine check_defined

end module c_symbols
