!> What object files of every processor and format have in common: bytes, names, places that get an address, and the reading of the text
module object_parts
  use, intrinsic :: iso_fortran_env, only: int64
  implicit none
  public

  type, public :: byte_list
    character(len=:), allocatable :: c
    integer :: length = 0
  end type byte_list

  integer, parameter :: s_none = 0, s_text = 1, s_data = 2, s_bss = 3, s_common = 4
  integer, parameter :: b_local = 0, b_global = 1, b_weak = 2
  type, public :: name_record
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
  integer, parameter :: f_distance = 1, f_address = 2, f_word = 3, f_optional = 4, f_got = 5, f_thread = 6, f_behind = 7, &
                        f_near = 8, f_short = 9
  type, public :: fix_record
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
  type, public :: export_record
    integer :: label, name
  end type export_record
  type(export_record), allocatable :: export(:)

  integer, parameter :: thread_bytes = 768

contains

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

  subroutine registers(text, at, a, b)
    character(len=*), intent(in) :: text
    integer, intent(inout) :: at
    integer, intent(out) :: a, b
    a = next_register(text, at)
    b = next_register(text, at)
  end subroutine registers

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

  !> The names for C stand for their labels: exported ones get the label's place, others lead to the name
  subroutine join_exports()
    integer :: i, n
    do i = 1, size(export)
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
  end subroutine join_exports

  pure logical function is_for_others(n)             ! a symbol that other object files see, or that is theirs
    integer, intent(in) :: n
    is_for_others = name(n)%binding /= b_local
    if (name(n)%section == s_common .and. .not. name(n)%is_known) is_for_others = .false.
    if (name(n)%section == s_none .and. .not. name(n)%is_known) is_for_others = .false.
  end function is_for_others

  !> Another object file may decide where it is
  pure logical function is_elsewhere(n)
    integer, intent(in) :: n
    is_elsewhere = name(n)%binding == b_weak .or. name(n)%section == s_none .or. name(n)%section == s_common
  end function is_elsewhere

  !> The instructions of ARM64 with a distance that is known
  subroutine set_branch(place, target)
    integer(int64), intent(in) :: place, target
    call add_bits(place, iand(shifta(target - place, 2), 67108863_int64))
  end subroutine set_branch

  subroutine set_near(f, mistake)                    ! 19 bits, for a condition or a load
    type(fix_record), intent(in) :: f
    character(len=:), allocatable, intent(inout) :: mistake
    if (name(f%name)%section /= s_text) mistake = 'no place '//spelling(f%name)
    if (.not. is_near(f%place, name(f%name)%place)) mistake = 'too far: '//spelling(f%name)
    call add_bits(f%place, 32*iand(shifta(name(f%name)%place - f%place, 2), 524287_int64))
  end subroutine set_near

  subroutine set_near_address(place, target)         ! adr and nop, if 21 bits are enough
    integer(int64), intent(in) :: place, target
    integer(int64) :: n
    n = target - place
    code%c(place + 1:place + 4) = low_first(int(z'10000000', int64) + iand(word_at(place), 31_int64) + &
                                            ishft(iand(n, 3_int64), 29) + 32*iand(shifta(n, 2), 524287_int64), 4)
    code%c(place + 5:place + 8) = low_first(int(z'd503201f', int64), 4)
  end subroutine set_near_address

  pure logical function is_near(place, target)
    integer(int64), intent(in) :: place, target
    is_near = abs(target - place) < 1048576
  end function is_near

  subroutine make_load(place)                        ! ldr d, [d, n] in place of add d, d, n
    integer(int64), intent(in) :: place
    call add_bits(place, int(z'68400000', int64))
  end subroutine make_load

  subroutine add_bits(place, bits)
    integer(int64), intent(in) :: place, bits
    code%c(place + 1:place + 4) = low_first(word_at(place) + bits, 4)
  end subroutine add_bits

  pure integer(int64) function word_at(place)
    integer(int64), intent(in) :: place
    integer :: i
    word_at = 0
    do i = 4, 1, -1
      word_at = 256*word_at + iachar(code%c(place + i:place + i))
    end do
  end function word_at

end module object_parts
