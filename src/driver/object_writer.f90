!> Makes an object file in the format ELF for x86-64 from text in the language of A2, see fortseed/docs/assembly.md, and these statements:
!>   .procedure NAME          a label for calls. In front of it stand 8 bytes for c_address: the distances to NAME.twin and NAME.place
!>   .data NAME ALIGNMENT     a label for the bytes and .word up to .end
!>   .word NAME NUMBER        an address and a number to add
!>   .common NAME BYTES ALIGNMENT "NAME FOR C"
!>   .same NAME "NAME FOR C"     data of another object file
!>   .global NAME             other object files see it. .weak NAME: they may have it, too
!>   .init NAME               the address of a procedure without arguments that C calls at the start
!>   .fini NAME               the same for the end
!> Behind the label c_names stands the table that c_calls describes. A name that is not defined is one of another object file.
module object_writer
  use, intrinsic :: iso_fortran_env, only: int8, int64
  implicit none
  private
  public :: assemble, defined_names

  type :: byte_list
    character(len=:), allocatable :: c
    integer :: length = 0
  end type byte_list

  integer, parameter :: s_none = 0, s_text = 1, s_data = 2, s_bss = 3, s_common = 4
  integer, parameter :: b_local = 0, b_global = 1, b_weak = 2
  type :: name_record
    integer :: first, last                           !! in names
    integer :: next                                  !! with the same hash
    integer :: section, binding, number              !! number: in the table of symbols
    logical :: is_same                               !! another object file has it under this name of ELF
    logical :: is_procedure, is_known                !! is_known: a name of ELF only
    integer(int64) :: place, bytes, alignment
  end type name_record
  type(name_record), allocatable :: name(:)
  integer :: count
  integer, allocatable :: bucket(:)
  type(byte_list) :: names

  ! A place that gets a distance or an address
  integer, parameter :: f_distance = 1, f_address = 2, f_word = 3, f_optional = 4, f_got = 5, f_thread = 6
  type :: fix_record
    integer :: kind, section, name
    integer(int64) :: place, number                  !! number: f_optional counts from the place number
  end type fix_record
  type(fix_record), allocatable :: fix(:)
  integer :: fixes

  type(byte_list) :: code, data
  integer(int64) :: empty_bytes, largest_alignment
  integer, allocatable :: start(:), finish(:)        ! names of .init and .fini
  logical :: has_thread_memory

  ! The present data
  integer :: data_name
  integer(int64) :: data_alignment, zeros
  logical :: is_in_data, has_values

  ! A name of ELF for a label: exported, or wanted from elsewhere
  type :: export_record
    integer :: label, name
  end type export_record
  type(export_record), allocatable :: export(:)

  integer, parameter :: thread_bytes = 768
  character(len=*), parameter :: hex = '0123456789abcdef'

contains

  !> source: what a later translation of the whole program needs, can be empty
  subroutine assemble(text, source, object, mistake)
    character(len=*), intent(in) :: text, source
    character(len=:), allocatable, intent(out) :: object
    character(len=:), allocatable, intent(out) :: mistake     !! empty: none
    integer :: at
    mistake = ''
    call open_all(len(text))
    at = 1
    do
      call skip(text, at)
      if (at > len(text)) exit
      call take_statement(text, at, mistake)
      if (mistake /= '') return
    end do
    call write_object(source, object, mistake)
  end subroutine assemble

  subroutine open_all(length)
    integer, intent(in) :: length
    integer :: room
    room = max(256, length/40)
    if (allocated(name)) deallocate (name, bucket, fix, start, finish, export)
    allocate (name(room), bucket(0:2*room - 1), fix(room), start(0), finish(0), export(0))
    bucket = 0
    count = 0
    fixes = 0
    empty_bytes = 0
    largest_alignment = 16
    has_thread_memory = .false.
    is_in_data = .false.
    call clear(names, 16*room)
    call clear(code, length/4 + 64)
    call clear(data, length/16 + 64)
    call put(code, repeat(achar(0), 8))              ! the distance to the data, which twins load: they stand where they are
  end subroutine open_all

  ! ------ Bytes

  subroutine clear(b, room)
    type(byte_list), intent(inout) :: b
    integer, intent(in) :: room
    if (allocated(b%c)) then
      if (len(b%c) < room) deallocate (b%c)
    end if
    if (.not. allocated(b%c)) allocate (character(len=room) :: b%c)
    b%length = 0
  end subroutine clear

  subroutine put(b, s)
    type(byte_list), intent(inout) :: b
    character(len=*), intent(in) :: s
    character(len=:), allocatable :: larger
    if (b%length + len(s) > len(b%c)) then
      allocate (character(len=2*(b%length + len(s))) :: larger)
      larger(:b%length) = b%c(:b%length)
      call move_alloc(larger, b%c)
    end if
    b%c(b%length + 1:b%length + len(s)) = s
    b%length = b%length + len(s)
  end subroutine put

  subroutine put_bytes(b, list)                      ! a few numbers from 0 to 255
    type(byte_list), intent(inout) :: b
    integer, intent(in) :: list(:)
    character(len=size(list)) :: s
    integer :: i
    do i = 1, size(list)
      s(i:i) = achar(list(i))
    end do
    call put(b, s)
  end subroutine put_bytes

  pure function low_first(number, bytes) result(s)   ! lowest byte first
    integer(int64), intent(in) :: number
    integer, intent(in) :: bytes
    character(len=bytes) :: s
    integer :: i
    do i = 1, bytes
      s(i:i) = achar(int(ibits(number, 8*(i - 1), 8)))
    end do
  end function low_first

  pure function word(number, bytes) result(s)
    integer, intent(in) :: number, bytes
    character(len=bytes) :: s
    s = low_first(int(number, int64), bytes)
  end function word

  ! ------ Names

  integer function number_of(s) result(n)
    character(len=*), intent(in) :: s
    integer :: place, i
    type(name_record), allocatable :: larger(:)
    place = 0
    do i = 1, len(s)
      place = iand(place*31 + iachar(s(i:i)), 16777215)
    end do
    place = modulo(place, size(bucket))
    n = bucket(place)
    do while (n > 0)
      if (name(n)%last - name(n)%first + 1 == len(s)) then
        if (names%c(name(n)%first:name(n)%last) == s) return
      end if
      n = name(n)%next
    end do
    if (count == size(name)) then
      allocate (larger(2*count))
      larger(:count) = name
      call move_alloc(larger, name)
    end if
    count = count + 1
    n = count
    name(n) = name_record(names%length + 1, names%length + len(s), bucket(place), s_none, b_local, 0, .false., .false., .false., &
                          0_int64, 0_int64, 1_int64)
    call put(names, s)
    bucket(place) = n
  end function number_of

  pure function spelling(n) result(s)
    integer, intent(in) :: n
    character(len=name(n)%last - name(n)%first + 1) :: s
    s = names%c(name(n)%first:name(n)%last)
  end function spelling

  subroutine define(n, section, place)
    integer, intent(in) :: n, section
    integer(int64), intent(in) :: place
    name(n)%section = section
    name(n)%place = place
  end subroutine define

  subroutine add_fix(kind, section, place, n, number)
    integer, intent(in) :: kind, section, n
    integer(int64), intent(in) :: place, number
    type(fix_record), allocatable :: larger(:)
    if (fixes == size(fix)) then
      allocate (larger(2*fixes))
      larger(:fixes) = fix
      call move_alloc(larger, fix)
    end if
    fixes = fixes + 1
    fix(fixes) = fix_record(kind, section, n, place, number)
  end subroutine add_fix

  ! ------ Reading

  subroutine skip(text, at)                          ! spaces, ends of lines and comments
    character(len=*), intent(in) :: text
    integer, intent(inout) :: at
    integer :: rest
    do while (at <= len(text))
      select case (text(at:at))
      case (' ', achar(10))
        at = at + 1
      case ('!')
        rest = index(text(at:), achar(10))
        if (rest == 0) rest = len(text) - at + 2
        at = at + rest - 1
      case default
        return
      end select
    end do
  end subroutine skip

  subroutine take_word(text, at, first, last)        ! at: behind it
    character(len=*), intent(in) :: text
    integer, intent(inout) :: at
    integer, intent(out) :: first, last
    do while (at <= len(text))
      if (text(at:at) /= ' ') exit
      at = at + 1
    end do
    first = at
    do while (at <= len(text))
      if (text(at:at) == ' ' .or. text(at:at) == achar(10)) exit
      at = at + 1
    end do
    last = at - 1
  end subroutine take_word

  integer function next_name(text, at)
    character(len=*), intent(in) :: text
    integer, intent(inout) :: at
    integer :: first, last
    call take_word(text, at, first, last)
    next_name = number_of(text(first:last))
  end function next_name

  integer(int64) function next_number(text, at)      ! hexadecimal
    character(len=*), intent(in) :: text
    integer, intent(inout) :: at
    integer :: first, last, i
    call take_word(text, at, first, last)
    next_number = 0
    do i = first, last
      next_number = ior(ishft(next_number, 4), int(digit(text(i:i)), int64))
    end do
  end function next_number

  integer function next_register(text, at)           ! t0 to t7
    character(len=*), intent(in) :: text
    integer, intent(inout) :: at
    integer :: first, last
    call take_word(text, at, first, last)
    next_register = iand(iachar(text(last:last)) - 48, 7)
  end function next_register

  pure integer function digit(c)                     ! -1: none
    character(len=1), intent(in) :: c
    select case (c)
    case ('0':'9')
      digit = iachar(c) - 48
    case ('a':'f')
      digit = iachar(c) - 87
    case default
      digit = -1
    end select
  end function digit

  pure integer(int64) function signed(n)             ! the 32 bits of n with sign
    integer(int64), intent(in) :: n
    signed = n
    if (n > 2147483647_int64 .and. n <= 4294967295_int64) signed = n - 4294967296_int64
  end function signed

  ! ------ Statements

  subroutine take_statement(text, at, mistake)
    character(len=*), intent(in) :: text
    integer, intent(inout) :: at
    character(len=:), allocatable, intent(inout) :: mistake
    integer :: first, last, a, b
    integer(int64) :: n
    select case (text(at:at))
    case (':')
      at = at + 1
      a = next_name(text, at)
      if (spelling(a) == 'c_names') then
        call take_table(text, at)
      else
        call define(a, s_text, int(code%length, int64))
      end if
      return
    case ('>')
      at = at + 1
      a = next_name(text, at)
      call put_distance(a)
      return
    case ('"')
      last = at + index(text(at + 1:), '"')
      call put(code, text(at + 1:last - 1))
      at = last + 1
      return
    end select
    call take_word(text, at, first, last)
    if (last == first + 1) then
      a = digit(text(first:first))
      b = digit(text(last:last))
      if (a >= 0 .and. b >= 0) then
        if (is_in_data) then
          call begin_values()
          call put(data, achar(16*a + b))
        else
          call put(code, achar(16*a + b))
        end if
        return
      end if
    end if
    select case (text(first:last))
    case ('set')
      a = next_register(text, at)
      n = next_number(text, at)
      if (n >= 0 .and. n <= 4294967295_int64) then
        call put_bytes(code, [65, 184 + a])
        call put(code, low_first(n, 4))
      else if (n >= -2147483648_int64 .and. n < 0) then
        call put_bytes(code, [73, 199, 192 + a])
        call put(code, low_first(n, 4))
      else
        call put_bytes(code, [73, 184 + a])
        call put(code, low_first(n, 8))
      end if
    case ('copy')
      call registers(text, at, a, b)
      call put_bytes(code, [77, 137, 192 + 8*b + a])
    case ('add')
      call registers(text, at, a, b)
      call put_bytes(code, [77, 1, 192 + 8*b + a])
    case ('add_number')
      a = next_register(text, at)
      call with_number(129, 192 + a, signed(next_number(text, at)))
    case ('subtract')
      call registers(text, at, a, b)
      call put_bytes(code, [77, 41, 192 + 8*b + a])
    case ('multiply')
      call registers(text, at, a, b)
      call put_bytes(code, [77, 15, 175, 192 + 8*a + b])
    case ('divide', 'remainder')
      call registers(text, at, a, b)
      call put_bytes(code, [76, 137, 192 + 8*a, 72, 153, 73, 247, 248 + b])          ! mov rax, a. cqo. idiv b
      if (text(first:first) == 'd') call put_bytes(code, [73, 137, 192 + a])
      if (text(first:first) == 'r') call put_bytes(code, [73, 137, 208 + a])
    case ('and')
      call registers(text, at, a, b)
      call put_bytes(code, [77, 33, 192 + 8*b + a])
    case ('or')
      call registers(text, at, a, b)
      call put_bytes(code, [77, 9, 192 + 8*b + a])
    case ('xor')
      call registers(text, at, a, b)
      call put_bytes(code, [77, 49, 192 + 8*b + a])
    case ('shift_left')
      call registers(text, at, a, b)
      call put_bytes(code, [76, 137, 193 + 8*b, 73, 211, 224 + a])
    case ('shift_right')
      call registers(text, at, a, b)
      call put_bytes(code, [76, 137, 193 + 8*b, 73, 211, 232 + a])
    case ('shift_right_signed')
      call registers(text, at, a, b)
      call put_bytes(code, [76, 137, 193 + 8*b, 73, 211, 248 + a])
    case ('extend32')
      a = next_register(text, at)
      call put_bytes(code, [77, 99, 192 + 9*a])
    case ('equal')
      call compare(text, at, 148)
    case ('less')
      call compare(text, at, 156)
    case ('less_equal')
      call compare(text, at, 158)
    case ('load8')
      call access(text, at, [77, 15, 182])
    case ('load32')
      call access(text, at, [77, 99])
    case ('load64')
      call access(text, at, [77, 139])
    case ('store8')
      call access(text, at, [69, 136])
    case ('store32')
      call access(text, at, [69, 137])
    case ('store64')
      call access(text, at, [77, 137])
    case ('address')                                 ! lea a, [rip + n]. mov a, [rip + n] for a name of another object file
      a = next_register(text, at)
      call put_bytes(code, [76, 141, 5 + 8*a, 0, 0, 0, 0])
      b = next_name(text, at)
      call add_fix(f_address, s_text, int(code%length - 4, int64), b, 0_int64)
    case ('address_in')                              ! the same for register 0 to 15 of x86-64
      a = int(next_number(text, at))
      call put_bytes(code, [72 + 4*(a/8), 141, 5 + 8*iand(a, 7), 0, 0, 0, 0])
      b = next_name(text, at)
      call add_fix(f_address, s_text, int(code%length - 4, int64), b, 0_int64)
    case ('jump')
      call put_bytes(code, [233])
      call put_distance(next_name(text, at))
    case ('jump_equal')
      call jump_with(text, at, 132)
    case ('jump_not_equal')
      call jump_with(text, at, 133)
    case ('jump_less')
      call jump_with(text, at, 140)
    case ('jump_less_equal')
      call jump_with(text, at, 142)
    case ('jump_outside')
      call jump_with(text, at, 131)
    case ('jump_outside_number')
      call jump_number(text, at, 131)
    case ('jump_is')
      call jump_number(text, at, 132)
    case ('jump_is_not')
      call jump_number(text, at, 133)
    case ('call')
      call put_bytes(code, [232])
      call put_distance(next_name(text, at))
    case ('call_address')
      a = next_register(text, at)
      call put_bytes(code, [65, 255, 208 + a])
    case ('jump_address')
      a = next_register(text, at)
      call put_bytes(code, [65, 255, 224 + a])
    case ('return')
      call put_bytes(code, [195])
    case ('push')
      a = next_register(text, at)
      call put_bytes(code, [65, 80 + a])
    case ('pop')
      a = next_register(text, at)
      call put_bytes(code, [65, 88 + a])
    case ('stack_to')
      a = next_register(text, at)
      call put_bytes(code, [73, 137, 224 + a])
    case ('stack_from')
      a = next_register(text, at)
      call put_bytes(code, [76, 137, 196 + 8*a])
    case ('reserve')
      call put_bytes(code, [72, 129, 236])
      call put(code, low_first(next_number(text, at), 4))
    case ('drop')
      call put_bytes(code, [72, 129, 196])
      call put(code, low_first(next_number(text, at), 4))
    case ('zeros')
      n = next_number(text, at)
      if (.not. is_in_data) then
        call put(code, repeat(achar(0), int(n)))
      else if (has_values) then
        call put(data, repeat(achar(0), int(n)))
      else
        zeros = zeros + n
      end if
    case ('.word')
      a = next_name(text, at)
      n = next_number(text, at)
      call begin_values()
      call add_fix(f_word, s_data, int(data%length, int64), a, n)
      call put(data, repeat(achar(0), 8))
    case ('.procedure')
      call begin_procedure(next_name(text, at))
    case ('.data')
      data_name = next_name(text, at)
      data_alignment = next_number(text, at)
      largest_alignment = max(largest_alignment, data_alignment)
      zeros = 0
      has_values = .false.
      is_in_data = .true.
    case ('.end')
      if (.not. has_values) then
        empty_bytes = aligned(empty_bytes, data_alignment)
        call define(data_name, s_bss, empty_bytes)
        empty_bytes = empty_bytes + zeros
      end if
      is_in_data = .false.
    case ('.common')
      a = next_name(text, at)
      name(a)%bytes = next_number(text, at)
      name(a)%alignment = next_number(text, at)
      name(a)%section = s_common
      name(a)%binding = b_global
      export = [export, export_record(a, next_string(text, at))]
    case ('.same')
      a = next_name(text, at)
      export = [export, export_record(a, next_string(text, at))]
      name(a)%section = s_common
      name(export(size(export))%name)%is_same = .true.
    case ('.global')
      a = next_name(text, at)
      name(a)%binding = b_global
    case ('.weak')
      a = next_name(text, at)
      name(a)%binding = b_weak
    case ('.init')
      start = [start, next_name(text, at)]
    case ('.fini')
      finish = [finish, next_name(text, at)]
    case default
      mistake = 'no instruction: '//text(max(1, first - 60):min(len(text), first + 20))
    end select
  end subroutine take_statement

  subroutine registers(text, at, a, b)
    character(len=*), intent(in) :: text
    integer, intent(inout) :: at
    integer, intent(out) :: a, b
    a = next_register(text, at)
    b = next_register(text, at)
  end subroutine registers

  subroutine put_distance(n)                         ! from the end of these 4 bytes
    integer, intent(in) :: n
    call add_fix(f_distance, s_text, int(code%length, int64), n, 0_int64)
    call put(code, repeat(achar(0), 4))
  end subroutine put_distance

  subroutine with_number(byte, last, n)              ! 49 81 ..: an operation with a number, short if 8 bits are enough
    integer, intent(in) :: byte, last
    integer(int64), intent(in) :: n
    if (n >= -128 .and. n <= 127) then
      call put_bytes(code, [73, byte + 2, last])
      call put(code, low_first(n, 1))
    else
      call put_bytes(code, [73, byte, last])
      call put(code, low_first(n, 4))
    end if
  end subroutine with_number

  subroutine compare(text, at, condition)            ! cmp a, b. setcc al. movzx a, al
    character(len=*), intent(in) :: text
    integer, intent(inout) :: at
    integer, intent(in) :: condition
    integer :: a, b
    call registers(text, at, a, b)
    call put_bytes(code, [77, 57, 192 + 8*b + a, 15, condition, 192, 76, 15, 182, 192 + 8*a])
  end subroutine compare

  subroutine access(text, at, instruction)           ! register, memory at register + n
    character(len=*), intent(in) :: text
    integer, intent(inout) :: at
    integer, intent(in) :: instruction(:)
    integer :: a, b, form
    integer(int64) :: n
    call registers(text, at, a, b)
    n = signed(next_number(text, at))
    form = 128
    if (n >= -128 .and. n <= 127) form = 64
    if (n == 0 .and. b /= 5) form = 0
    call put_bytes(code, instruction)
    call put_bytes(code, [form + 8*a + b])
    if (b == 4) call put_bytes(code, [36])
    if (form == 64) call put(code, low_first(n, 1))
    if (form == 128) call put(code, low_first(n, 4))
  end subroutine access

  subroutine jump_with(text, at, condition)          ! cmp a, b. jcc
    character(len=*), intent(in) :: text
    integer, intent(inout) :: at
    integer, intent(in) :: condition
    integer :: a, b
    call registers(text, at, a, b)
    call put_bytes(code, [77, 57, 192 + 8*b + a, 15, condition])
    call put_distance(next_name(text, at))
  end subroutine jump_with

  subroutine jump_number(text, at, condition)        ! cmp a, n. jcc
    character(len=*), intent(in) :: text
    integer, intent(inout) :: at
    integer, intent(in) :: condition
    integer :: a
    a = next_register(text, at)
    call with_number(129, 248 + a, signed(next_number(text, at)))
    call put_bytes(code, [15, condition])
    call put_distance(next_name(text, at))
  end subroutine jump_number

  subroutine begin_procedure(n)
    integer, intent(in) :: n
    integer(int64) :: entry
    call put(code, repeat(char(204), int(modulo(-code%length - 8, 16))))
    entry = code%length + 8
    call add_fix(f_optional, s_text, entry - 8, number_of(spelling(n)//'.twin'), entry)
    call add_fix(f_optional, s_text, entry - 4, number_of(spelling(n)//'.place'), entry)
    call put(code, repeat(achar(0), 8))
    call define(n, s_text, entry)
    name(n)%is_procedure = .true.
  end subroutine begin_procedure

  subroutine begin_values()                          ! data that are not only zeros
    if (has_values) return
    has_values = .true.
    call put(data, repeat(achar(0), int(aligned(int(data%length, int64), data_alignment)) - data%length))
    call define(data_name, s_data, int(data%length, int64))
    call put(data, repeat(achar(0), int(zeros)))
  end subroutine begin_values

  pure integer(int64) function aligned(n, alignment)
    integer(int64), intent(in) :: n, alignment
    aligned = alignment*((n + alignment - 1)/alignment)
  end function aligned

  integer function next_string(text, at)             ! "NAME"
    character(len=*), intent(in) :: text
    integer, intent(inout) :: at
    integer :: last
    call skip(text, at)
    last = at + index(text(at + 1:), '"')
    next_string = number_of(text(at + 1:last - 1)//achar(1))         ! a name of ELF differs from an equal label
    name(next_string)%is_known = .true.
    at = last + 1
  end function next_string

  subroutine take_table(text, at)
    character(len=*), intent(in) :: text
    integer, intent(inout) :: at
    integer(int64) :: kind
    integer :: label, n
    do
      call skip(text, at)
      if (at > len(text)) return
      kind = next_number(text, at)
      if (kind == 0) return
      call skip(text, at)
      at = at + 1                                    ! >
      label = next_name(text, at)
      select case (int(kind))
      case (1, 5)
        n = next_string(text, at)
        if (kind == 1) name(n)%binding = b_global
        if (name(n)%binding == b_local) name(n)%binding = b_weak
        call add_fix(f_got, s_text, int(label, int64), n, 0_int64)   ! the place of the label is known later
      case (2)
        call add_fix(f_got, s_text, int(label, int64), 0, 0_int64)
      case (3)
        n = next_string(text, at)
        export = [export, export_record(label, n)]
      case (4)
        has_thread_memory = .true.
        call add_fix(f_thread, s_text, int(label, int64), 0, 0_int64)
      end select
      if (next_number(text, at) /= 0) return         ! the byte behind the name
    end do
  end subroutine take_table

  !> The names of ELF that the object file just made has for others, each with a byte 0 behind it, for the table of an archive
  function defined_names(number) result(list)
    integer, intent(out) :: number
    character(len=:), allocatable :: list
    integer :: i, last
    list = ''
    number = 0
    do i = 1, count
      if (name(i)%binding == b_local .or. name(i)%section == s_none .or. name(i)%is_same) cycle
      if (name(i)%section == s_common .and. .not. name(i)%is_known) cycle
      last = name(i)%last
      if (name(i)%is_known) last = last - 1
      number = number + 1
      if (.not. name(i)%is_known) list = list//start_of_name(i)
      list = list//names%c(name(i)%first:last)//achar(0)
    end do
  end function defined_names

  function start_of_name(n) result(s)                ! C has to tell names of the start or the library from its own ones
    integer, intent(in) :: n
    character(len=:), allocatable :: s
    s = ''
    if (scan(names%c(name(n)%first:name(n)%last), '.') == 0) s = 'ffc.'
  end function start_of_name

  ! ------ The file

  subroutine write_object(source, object, mistake)
    character(len=*), intent(in) :: source
    character(len=:), allocatable, intent(out) :: object
    character(len=:), allocatable, intent(inout) :: mistake
    integer, parameter :: r_64 = 1, r_pc32 = 2, r_plt32 = 4, r_gotpcrel = 9, r_gottpoff = 22, r_gotpcrelx = 42
    integer, parameter :: sections = 16
    type(byte_list) :: symbols, strings, code_places, data_places, start_places, finish_places, section_names, out
    integer(int64) :: place, begin(sections), bytes(sections), table
    integer :: i, n, symbol, sections_first

    call clear(symbols, 24*(count + 8))
    call clear(strings, names%length + count + 8)
    call clear(code_places, 24*(fixes/2 + 8))
    call clear(data_places, 24*(fixes/2 + 8))
    call clear(start_places, 24*(size(start) + 1))
    call clear(finish_places, 24*(size(finish) + 1))
    call clear(section_names, 200)
    call put(strings, achar(0))
    symbol = 0
    call add_symbol(0, 0, 0, 0_int64, 0_int64)
    call add_symbol(0, 3, 1, 0_int64, 0_int64)       ! the sections .text, .data, .bss, .tbss
    call add_symbol(0, 3, 2, 0_int64, 0_int64)
    call add_symbol(0, 3, 3, 0_int64, 0_int64)
    call add_symbol(0, 6, 4, 0_int64, 0_int64)
    sections_first = symbol

    do i = 1, size(export)                           ! the label has a name for C
      n = export(i)%name
      associate (label => name(export(i)%label))
        if (label%section == s_none) cycle
        name(n)%binding = b_global
        if (name(n)%is_same) then
          label%number = -n
          cycle
        end if
        name(n)%section = label%section
        name(n)%place = label%place
        name(n)%bytes = label%bytes
        name(n)%alignment = label%alignment
        name(n)%is_procedure = label%is_procedure .or. label%section == s_text
        if (label%section == s_common) label%number = -n         ! references go to it
      end associate
    end do
    do i = 1, count
      if (name(i)%binding == b_local) cycle
      if (name(i)%section == s_common .and. .not. name(i)%is_known) cycle
      if (name(i)%section == s_none .and. .not. name(i)%is_known) cycle
      call add_name(i)
    end do
    do i = 1, count
      if (name(i)%number >= 0) cycle
      name(i)%number = name(-name(i)%number)%number
    end do

    do i = 1, fixes
      associate (f => fix(i))
        select case (f%kind)
        case (f_optional)
          if (name(f%name)%section /= s_text) cycle
          code%c(f%place + 1:f%place + 4) = low_first(name(f%name)%place - f%number, 4)
        case (f_distance)
          if (name(f%name)%section == s_text .and. name(f%name)%binding /= b_weak) then
            code%c(f%place + 1:f%place + 4) = low_first(name(f%name)%place - f%place - 4, 4)
          else
            call add_place(code_places, f%place, r_plt32, symbol_of(f%name), -4_int64)
          end if
        case (f_address)
          n = f%name
          if (name(n)%binding == b_weak .or. name(n)%section == s_none .or. name(n)%section == s_common) then
            code%c(f%place - 1:f%place - 1) = char(139)
            call add_place(code_places, f%place, r_gotpcrelx, symbol_of(n), -4_int64)
          else if (name(n)%section == s_text) then
            code%c(f%place + 1:f%place + 4) = low_first(name(n)%place - f%place - 4, 4)
          else
            call add_place(code_places, f%place, r_pc32, name(n)%section, name(n)%place - 4)
          end if
        case (f_word)
          n = f%name
          if (name(n)%binding == b_weak .or. name(n)%section == s_none .or. name(n)%section == s_common) then
            call add_place(data_places, f%place, r_64, symbol_of(n), f%number)
          else
            call add_place(data_places, f%place, r_64, name(n)%section, name(n)%place + f%number)
          end if
        case (f_got)
          place = name(int(f%place))%place
          if (f%name == 0) then
            code%c(place + 1:place + 4) = low_first(-place - 4, 4)
          else
            call add_place(code_places, place, r_gotpcrel, symbol_of(f%name), -4_int64)
          end if
        case (f_thread)
          call add_place(code_places, name(int(f%place))%place, r_gottpoff, 4, -4_int64)
        end select
      end associate
    end do
    do i = 1, size(start)
      call add_place(start_places, 8_int64*(i - 1), r_64, s_text, name(start(i))%place)
    end do
    do i = 1, size(finish)
      call add_place(finish_places, 8_int64*(i - 1), r_64, s_text, name(finish(i))%place)
    end do
    do i = 1, size(start) + size(finish)
      n = finish(max(1, i - size(start)))
      if (i <= size(start)) n = start(i)
      if (name(n)%section /= s_text) mistake = 'no procedure '//spelling(n)
    end do

    call clear(out, code%length + data%length + symbols%length + strings%length + code_places%length + data_places%length + &
               len(source) + 4000)
    call put(out, achar(127)//'ELF'//achar(2)//achar(1)//achar(1)//repeat(achar(0), 9))
    call put(out, word(1, 2)//word(62, 2)//word(1, 4)//repeat(achar(0), 24))
    call put(out, word(0, 4)//word(64, 2)//word(0, 4)//word(64, 2)//word(sections, 2)//word(sections - 1, 2))
    call add_contents(2, code%c(:code%length))
    call add_contents(3, data%c(:data%length))
    begin(4) = out%length
    bytes(4) = empty_bytes
    begin(5) = out%length
    bytes(5) = merge(thread_bytes, 0, has_thread_memory)
    call add_contents(6, repeat(achar(0), 8*size(start)))
    call add_contents(7, code_places%c(:code_places%length))
    call add_contents(8, data_places%c(:data_places%length))
    call add_contents(9, start_places%c(:start_places%length))
    call add_contents(10, symbols%c(:symbols%length))
    call add_contents(11, strings%c(:strings%length))
    call add_contents(12, source)
    call add_contents(13, '')
    call add_contents(14, repeat(achar(0), 8*size(finish)))
    call add_contents(15, finish_places%c(:finish_places%length))
    begin(1) = 0
    bytes(1) = 0
    call clear(code_places, 64*sections)             ! the table of sections
    call add_section(1, '', 0, 0, 0, 0, 0, 0)
    call add_section(2, '.text', 1, 6, 0, 0, 16, 0)
    call add_section(3, '.data', 1, 3, 0, 0, int(largest_alignment), 0)
    call add_section(4, '.bss', 8, 3, 0, 0, int(largest_alignment), 0)
    call add_section(5, '.tbss', 8, 1027, 0, 0, 16, 0)
    call add_section(6, '.init_array', 14, 3, 0, 0, 8, 8)
    call add_section(7, '.rela.text', 4, 64, 9, 1, 8, 24)
    call add_section(8, '.rela.data', 4, 64, 9, 2, 8, 24)
    call add_section(9, '.rela.init_array', 4, 64, 9, 5, 8, 24)
    call add_section(10, '.symtab', 2, 0, 10, sections_first, 8, 24)
    call add_section(11, '.strtab', 3, 0, 0, 0, 1, 0)
    call add_section(12, '.fortran', 1, 0, 0, 0, 1, 0)
    call add_section(13, '.note.GNU-stack', 1, 0, 0, 0, 1, 0)
    call add_section(14, '.fini_array', 15, 3, 0, 0, 8, 8)
    call add_section(15, '.rela.fini_array', 4, 64, 9, 13, 8, 24)
    begin(16) = 0
    bytes(16) = 0
    call add_section(16, '.shstrtab', 3, 0, 0, 0, 1, 0)
    call add_contents(16, section_names%c(:section_names%length))
    code_places%c(64*15 + 25:64*15 + 32) = low_first(begin(16), 8)
    code_places%c(64*15 + 33:64*15 + 40) = low_first(bytes(16), 8)
    call put(out, repeat(achar(0), modulo(-out%length, 8)))
    table = out%length
    call put(out, code_places%c(:code_places%length))
    out%c(41:48) = low_first(table, 8)
    object = out%c(:out%length)

  contains

    subroutine add_symbol(string, info, section, value, size)
      integer, intent(in) :: string, info, section
      integer(int64), intent(in) :: value, size
      call put(symbols, word(string, 4)//achar(info)//achar(0)//word(section, 2)//low_first(value, 8)//low_first(size, 8))
      symbol = symbol + 1
    end subroutine add_symbol

    subroutine add_name(n)                           ! that other object files know
      integer, intent(in) :: n
      integer :: string, type, last
      string = strings%length
      if (.not. name(n)%is_known) call put(strings, start_of_name(n))
      last = name(n)%last
      if (name(n)%is_known) last = last - 1
      call put(strings, names%c(name(n)%first:last)//achar(0))
      name(n)%number = symbol
      type = 0
      if (name(n)%section /= s_none) type = merge(2, 1, name(n)%is_procedure)
      if (name(n)%section == s_common) then
        call add_symbol(string, 17, 65522, name(n)%alignment, name(n)%bytes)
      else
        call add_symbol(string, 16*name(n)%binding + type, name(n)%section, name(n)%place, 0_int64)
      end if
    end subroutine add_name

    integer function symbol_of(n)                    ! one that is not defined here gets its symbol at its first use
      integer, intent(in) :: n
      if (name(n)%number == 0) then
        if (name(n)%binding == b_local) name(n)%binding = b_global
        call add_name(n)
      end if
      symbol_of = name(n)%number
    end function symbol_of

    subroutine add_place(list, at, type, symbol, number)
      type(byte_list), intent(inout) :: list
      integer(int64), intent(in) :: at, number
      integer, intent(in) :: type, symbol
      call put(list, low_first(at, 8)//word(type, 4)//word(symbol, 4)//low_first(number, 8))
    end subroutine add_place

    subroutine add_contents(number, s)
      integer, intent(in) :: number
      character(len=*), intent(in) :: s
      call put(out, repeat(achar(0), modulo(-out%length, 16)))
      begin(number) = out%length
      bytes(number) = len(s)
      call put(out, s)
    end subroutine add_contents

    subroutine add_section(number, title, type, flags, link, info, alignment, entry)
      integer, intent(in) :: number, type, flags, link, info, alignment, entry
      character(len=*), intent(in) :: title
      call put(code_places, word(section_names%length, 4)//word(type, 4)//word(flags, 8)//word(0, 8)// &
               low_first(begin(number), 8)//low_first(bytes(number), 8)//word(link, 4)//word(info, 4)// &
               word(alignment, 8)//word(entry, 8))
      call put(section_names, title//achar(0))
    end subroutine add_section
  end subroutine write_object

end module object_writer
