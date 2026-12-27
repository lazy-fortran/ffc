! Where Fortran objects stand in memory: sizes, places of components, names in the output and initial values.
!
! symbol%place is the size of a derived type, the distance of a component from the beginning of its type, the name in the output
! of a procedure or saved variable, the place of a local variable, and the first parameter that belongs to a dummy argument.
module fortran_layout
  use, intrinsic :: iso_fortran_env, only: int64
  use buffers, only: buffer, open_buffer, put_text, put_byte_to
  use names, only: enter_name, put_name
  use fortran_tokens, only: spelling, token
  use messages, only: reject
  use tree, only: node, e_literal, e_name, e_constructor
  use symbols, only: symbol, symbols_used, types, scope, entry, b_integer, b_logical, b_character, b_derived, s_type, &
                     s_constant, s_variable, s_subroutine, s_function, intent_in
  use constant_values, only: find_value, get_character
  use ir, only: t_i8, t_i16, t_i32, t_i64
  use data_image, only: open_image, put_byte_in_image, write_image
  implicit none
  private
  public :: lay_out_types, name_symbols, bytes_of, alignment_of, ir_type, variable_bytes, is_by_value, parameter_count, &
            has_allocatable, has_start, write_start, write_template, write_literal, write_message, new_name, d_address, &
                d_origin, d_lower, &
            d_extent, d_stride, descriptor_bytes

  ! The descriptor of an array: address of the first element, 0 if not allocated. Address of the element with the index 0,
  ! whether there is one or not. Then for each dimension the first index, the number of elements and the distance between two of
  ! them.
  integer, parameter :: d_address = 0, d_origin = 8, d_lower = 16, d_extent = 24, d_stride = 32
  integer, parameter :: descriptor_bytes = 40

  type(buffer) :: long_name
  integer :: own_names                               ! so far

contains

  function ir_type(type) result(t)                   ! of an integer or logical value
    integer, intent(in) :: type
    integer :: t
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
  end function ir_type

  function bytes_of(type) result(bytes)              ! of one value
    integer, intent(in) :: type
    integer(int64) :: bytes
    select case (types(type)%base)
    case (b_character)
      bytes = types(type)%length
    case (b_derived)
      bytes = symbol(types(type)%symbol)%place
    case default
      bytes = types(type)%kind
    end select
  end function bytes_of

  function alignment_of(type) result(alignment)
    integer, intent(in) :: type
    integer :: alignment
    alignment = 8
    if (types(type)%base == b_character) alignment = 1
    if (types(type)%base == b_integer .or. types(type)%base == b_logical) alignment = types(type)%kind
  end function alignment_of

  function variable_bytes(s) result(bytes)
    integer, intent(in) :: s
    integer(int64) :: bytes
    bytes = descriptor_bytes
    if (.not. symbol(s)%is_allocatable) bytes = symbol(s)%elements*bytes_of(symbol(s)%type)
  end function variable_bytes

  subroutine lay_out_types()                         ! a type is declared before it is used in another one
    integer :: s, e, alignment
    integer(int64) :: top
    do s = 1, symbols_used
      if (symbol(s)%kind /= s_type) cycle
      top = 0
      e = scope(symbol(s)%inner)%first
      do while (e /= 0)
        alignment = 8
        if (.not. symbol(entry(e)%symbol)%is_allocatable) alignment = alignment_of(symbol(entry(e)%symbol)%type)
        top = alignment*((top + alignment - 1)/alignment)
        symbol(entry(e)%symbol)%place = top
        top = top + variable_bytes(entry(e)%symbol)
        e = entry(e)%next
      end do
      symbol(s)%place = 8*((top + 7)/8)
    end do
  end subroutine lay_out_types

  ! ------ Procedures and arguments

  ! Such an argument is passed as a value. A procedure outside of modules gets addresses, because callers need not know its
  ! interface
  function is_by_value(s) result(answer)             ! a dummy argument
    integer, intent(in) :: s
    logical :: answer
    answer = symbol(s)%intent == intent_in .and. symbol(s)%rank == 0
    if (types(symbol(s)%type)%base /= b_integer .and. types(symbol(s)%type)%base /= b_logical) answer = .false.
    if (symbol(scope(symbol(s)%scope)%owner)%is_external) answer = .false.
  end function is_by_value

  function parameter_count(s) result(count)          ! for a dummy argument. A text needs length and address
    integer, intent(in) :: s
    integer :: count
    count = 1
    if (types(symbol(s)%type)%base == b_character .and. symbol(s)%rank == 0) count = 2
  end function parameter_count

  ! ------ Names in the output: module.procedure. A program begins with the procedure start

  subroutine name_symbols()
    integer :: s
    logical :: is_data
    call open_buffer(long_name, 300)
    own_names = 0
    do s = 1, symbols_used
      if (symbol(s)%token == 0) cycle
      is_data = symbol(s)%argument == 0 .and. (symbol(s)%kind == s_variable .and. symbol(s)%is_saved .or. &
                                               symbol(s)%kind == s_constant .and. (symbol(s)%rank > 0 .or. is_text(s)))
      if (.not. is_data .and. symbol(s)%kind /= s_subroutine .and. symbol(s)%kind /= s_function) cycle
      long_name%length = 0
      if (symbol(s)%is_external) call put_text(long_name, '.')          ! no name in assembly begins like this
      if (.not. symbol(s)%is_external) call put_owner(symbol(s)%scope)
      call put_name(long_name, spelling, symbol(s)%name)
      call close_name(symbol(s)%place)
    end do
  end subroutine name_symbols

  function is_text(s) result(answer)
    integer, intent(in) :: s
    logical :: answer
    answer = .false.
    if (symbol(s)%type > 0) answer = types(symbol(s)%type)%base == b_character
  end function is_text

  recursive subroutine put_owner(place)
    integer, intent(in) :: place
    integer :: s
    s = scope(place)%owner
    if (s == 0) return
    if (.not. symbol(s)%is_external) call put_owner(symbol(s)%scope)
    call put_name(long_name, spelling, symbol(s)%name)
    call put_text(long_name, '.')
  end subroutine put_owner

  subroutine close_name(name)
    integer(int64), intent(out) :: name
    integer :: n
    call enter_name(spelling, long_name%c(1:long_name%length), n)
    name = n
  end subroutine close_name

  subroutine new_name(name)                          ! data without a name in the program
    integer, intent(out) :: name
    integer(int64) :: long
    integer :: digits
    own_names = own_names + 1
    long_name%length = 0
    call put_text(long_name, '.')
    digits = own_names
    do while (digits > 0)
      call put_byte_to(long_name, 48 + mod(digits, 10))
      digits = digits/10
    end do
    call close_name(long)
    name = int(long)
  end subroutine new_name

  ! ------ Initial values

  function has_allocatable(type) result(answer)
    integer, intent(in) :: type
    logical :: answer
    integer :: e
    answer = .false.
    if (types(type)%base /= b_derived) return
    e = scope(symbol(types(type)%symbol)%inner)%first
    do while (e /= 0)
      if (symbol(entry(e)%symbol)%is_allocatable) answer = .true.
      e = entry(e)%next
    end do
  end function has_allocatable

  recursive function has_start(type) result(answer)  ! a new variable of this type has a value
    integer, intent(in) :: type
    logical :: answer
    integer :: e, s
    answer = .false.
    if (types(type)%base /= b_derived) return
    e = scope(symbol(types(type)%symbol)%inner)%first
    do while (e /= 0)
      s = entry(e)%symbol
      if (symbol(s)%start > 0 .or. symbol(s)%is_allocatable) answer = .true.
      if (has_start(symbol(s)%type)) answer = .true.
      e = entry(e)%next
    end do
  end function has_start

  subroutine write_start(s)                          ! the data of a saved variable or constant array
    integer, intent(in) :: s
    call open_image()
    call put_variable(0, s)
    call write_image(int(symbol(s)%place), variable_bytes(s), 8)
  end subroutine write_start

  subroutine write_template(type, name)              ! a new variable of a derived type
    integer, intent(in) :: type
    integer, intent(out) :: name
    call new_name(name)
    call open_image()
    call put_components(0, type)
    call write_image(name, bytes_of(type), 8)
  end subroutine write_template

  recursive subroutine put_variable(place, s)
    integer, intent(in) :: place, s
    integer(int64) :: i, bytes
    integer :: value
    if (symbol(s)%is_allocatable) return
    bytes = bytes_of(symbol(s)%type)
    value = symbol(s)%start
    if (value > 0) then
      if (node(value)%kind == e_constructor) value = node(value)%child
    end if
    if (value == 0 .and. .not. has_start(symbol(s)%type)) return
    do i = 0, symbol(s)%elements - 1
      if (value == 0) then
        call put_components(place + int(i*bytes), symbol(s)%type)
      else
        call put_value(place + int(i*bytes), symbol(s)%type, value)
        if (node(symbol(s)%start)%kind == e_constructor) value = node(value)%next
      end if
    end do
  end subroutine put_variable

  recursive subroutine put_components(place, type)
    integer, intent(in) :: place, type
    integer :: e
    e = scope(symbol(types(type)%symbol)%inner)%first
    do while (e /= 0)
      call put_variable(place + int(symbol(entry(e)%symbol)%place), entry(e)%symbol)
      e = entry(e)%next
    end do
  end subroutine put_components

  recursive subroutine put_value(place, type, n)
    integer, intent(in) :: place, type, n
    integer(int64) :: value
    logical :: is_known
    integer :: i, at, byte
    if (types(type)%base == b_character) then
      if (node(n)%kind == e_name) then
        if (symbol(node(n)%symbol)%kind == s_constant .and. node(n)%rank == 0) then
          call put_value(place, type, symbol(node(n)%symbol)%start)
          return
        end if
      end if
      if (node(n)%kind /= e_literal) call reject(node(n)%token, 'value not supported')
      at = 0
      do i = 0, types(type)%length - 1               ! filled with spaces or cut
        byte = 32
        if (i == 0 .or. at > 0) call get_character(node(n)%token, at, byte)
        if (at == 0) byte = 32
        call put_byte_in_image(place + i, byte)
      end do
      return
    end if
    call find_value(n, value, is_known)
    if (.not. is_known) call reject(node(n)%token, 'has to be constant')
    do i = 1, types(type)%kind
      call put_byte_in_image(place + i - 1, int(iand(ishft(value, 8 - 8*i), 255_int64)))
    end do
  end subroutine put_value

  subroutine write_literal(n, name)                  ! a text
    integer, intent(in) :: n
    integer, intent(out) :: name
    call new_name(name)
    call open_image()
    call put_value(0, node(n)%type, n)
    call write_image(name, bytes_of(node(n)%type), 1)
  end subroutine write_literal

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

end module fortran_layout
