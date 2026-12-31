!> The object file of object_parts in the format Mach-O for ARM64, see mach-o/loader.h, mach-o/nlist.h and mach-o/arm64/reloc.h
module mach_o_writer
  use, intrinsic :: iso_fortran_env, only: int64
  use object_parts
  implicit none
  private
  public :: write_mach_o

  ! The sections in the order of the file. s_text, s_data and s_bss of object_parts are 1 to 3
  integer, parameter :: sections = 5, n_text = 1, n_data = 2, n_start = 3, n_source = 4, n_bss = 5
  character(len=16), parameter :: title(sections) = [character(len=16) :: '__text', '__data', '__mod_init_func', '__fortran', '__bss']
  character(len=16), parameter :: segment(sections) = [character(len=16) :: '__TEXT', '__DATA', '__DATA', '__DWARF', '__DATA']
  integer, parameter :: flags(sections) = [-2147482624, 0, 9, 33554432, 1]                 !! 80000400: instructions, 9: C calls them
  integer, parameter :: r_address = 0, r_branch = 2, r_page = 3, r_in_page = 4, r_got_page = 5, r_got_in_page = 6
  integer, parameter :: here = 14, for_all = 1, hidden = 16     !! bits of the type of a symbol
  integer(int64), parameter :: is_missing = 0        !! as the alignment of a name
  integer, parameter :: commands = 4, command_bytes = 72 + 80*sections + 24 + 24 + 80, header_bytes = 32

contains

  subroutine write_mach_o(source, object, mistake)
    character(len=*), intent(in) :: source
    character(len=:), allocatable, intent(out) :: object
    character(len=:), allocatable, intent(inout) :: mistake
    type(byte_list) :: symbols, strings, places(sections), out
    integer(int64) :: address(sections), bytes(sections), offset(sections)
    integer(int64) :: end_of_file, end_of_memory, table, table_of_strings
    integer :: i, n, symbol, place(sections), round, first(4), alignment(sections)

    if (size(finish) > 0 .or. has_thread_memory) then
      mistake = 'no .fini and no memory of threads on macOS'
      return
    end if
    ! A name that may be missing gets a place of its own with 4 bytes 0, see address_if, which a definition elsewhere replaces
    call join_exports()
    call note_uses()
    do i = 1, count
      if (name(i)%binding /= b_weak .or. name(i)%section /= s_none .or. name(i)%number == 0) cycle
      call define(i, s_text, int(code%length, int64))
      call put(code, repeat(achar(0), 4))
      name(i)%alignment = is_missing
    end do
    do i = 1, count                                  ! ld joins equal names of several files only if they have bytes in the file
      if (name(i)%binding /= b_weak .or. name(i)%section /= s_bss) cycle
      call put(data, repeat(achar(0), int(modulo(-int(data%length, int64), largest_alignment))))
      call define(i, s_data, int(data%length, int64))
      call put(data, repeat(achar(0), int(name(i)%bytes)))
    end do

    bytes = [int(code%length, int64), int(data%length, int64), 8_int64*size(start), int(len(source), int64), empty_bytes]
    alignment = [4, exponent_of(largest_alignment), 3, 0, exponent_of(largest_alignment)]
    end_of_memory = 0
    do i = 1, sections
      address(i) = aligned(end_of_memory, 2_int64**alignment(i))
      end_of_memory = address(i) + bytes(i)
      offset(i) = address(i) + header_bytes + command_bytes
    end do
    end_of_file = address(n_source) + bytes(n_source) + header_bytes + command_bytes

    ! The table has first the names of this file only, then those for others, then those from others
    call clear(symbols, 16*(count + 8))
    call clear(strings, names%length + 8*count + 8)
    call put(strings, achar(0))
    symbol = 0
    do round = 1, 3
      first(round) = symbol
      do i = 1, count
        if (name(i)%number < 0) cycle
        if (round_of(i) == round) call add_name(i)
      end do
    end do
    first(4) = symbol
    do i = 1, count
      if (name(i)%number < 0) name(i)%number = name(-name(i)%number)%number
    end do

    do i = 1, sections
      call clear(places(i), 8*(2*fixes + size(start)) + 8)
    end do
    do i = 1, fixes
      call apply(fix(i))
    end do
    do i = 1, size(start)
      if (name(start(i))%section /= s_text) mistake = 'no procedure '//spelling(start(i))
      call add_place(n_start, 8_int64*(i - 1), r_address, start(i))
    end do

    call clear(out, int(end_of_file) + symbols%length + strings%length + 32*fixes + 1000)
    end_of_file = aligned(end_of_file, 8_int64)
    do i = 1, sections
      place(i) = int(end_of_file)
      end_of_file = end_of_file + places(i)%length
    end do
    table = end_of_file
    table_of_strings = table + symbols%length
    call put(out, low_first(int(z'feedfacf', int64), 4)//low_first(int(z'0100000c', int64), 4)//word(0, 4)//word(1, 4)// &
             word(commands, 4)//word(command_bytes, 4)//word(0, 8))
    call put(out, word(25, 4)//word(72 + 80*sections, 4)//repeat(achar(0), 16)//word(0, 8)//low_first(end_of_memory, 8)// &
             low_first(offset(1), 8)//low_first(offset(n_source) + bytes(n_source) - offset(1), 8)//word(7, 4)//word(7, 4)// &
             word(sections, 4)//word(0, 4))
    do i = 1, sections
      n = places(i)%length/8
      call put(out, padded(title(i))//padded(segment(i))//low_first(address(i), 8)//low_first(bytes(i), 8)// &
               low_first(merge(0_int64, offset(i), i == n_bss), 4)//word(alignment(i), 4)//word(merge(place(i), 0, n > 0), 4)// &
               word(n, 4)//word(flags(i), 4)//word(0, 12))
    end do
    call put(out, word(50, 4)//word(24, 4)//word(1, 4)//word(720896, 4)//word(720896, 4)//word(0, 4))              ! macOS 11
    call put(out, word(2, 4)//word(24, 4)//low_first(table, 4)//word(symbol, 4)//low_first(table_of_strings, 4)// &
             word(strings%length, 4))
    call put(out, word(11, 4)//word(80, 4)//word(first(1), 4)//word(first(2) - first(1), 4)//word(first(2), 4)// &
             word(first(3) - first(2), 4)//word(first(3), 4)//word(first(4) - first(3), 4)//repeat(achar(0), 48))
    call place_at(offset(n_text), code%c(:code%length))
    call place_at(offset(n_data), data%c(:data%length))
    call place_at(offset(n_start), repeat(achar(0), 8*size(start)))
    call place_at(offset(n_source), source)
    do i = 1, sections
      call place_at(int(place(i), int64), places(i)%c(:places(i)%length))
    end do
    call place_at(table, symbols%c(:symbols%length))
    call put(out, strings%c(:strings%length))
    object = out%c(:out%length)

  contains

    subroutine place_at(at, s)
      integer(int64), intent(in) :: at
      character(len=*), intent(in) :: s
      call put(out, repeat(achar(0), int(at) - out%length))
      call put(out, s)
    end subroutine place_at

    subroutine note_uses()                           ! number 1: a place needs a symbol for this name
      integer :: i
      do i = 1, fixes
        if (needs_symbol(fix(i))) call note_use(fix(i)%name)
      end do
      do i = 1, size(start)
        call note_use(start(i))
      end do
    end subroutine note_uses

    subroutine note_use(n)
      integer, intent(in) :: n
      integer :: k
      k = n
      if (name(n)%number < 0) k = -name(n)%number
      name(k)%number = 1
      if (name(k)%section == s_none .and. name(k)%binding == b_local) name(k)%binding = b_global
    end subroutine note_use

    logical function needs_symbol(f)
      type(fix_record), intent(in) :: f
      select case (f%kind)
      case (f_distance)
        needs_symbol = name(f%name)%section /= s_text .or. name(f%name)%binding == b_weak
      case (f_address)
        needs_symbol = is_elsewhere(f%name) .or. name(f%name)%section /= s_text
        if (.not. needs_symbol) needs_symbol = .not. is_near(f%place, name(f%name)%place)
      case (f_word)
        needs_symbol = .true.
      case default
        needs_symbol = .false.
      end select
    end function needs_symbol

    integer function round_of(n)
      integer, intent(in) :: n
      round_of = 0
      if (is_for_others(n) .or. name(n)%number > 0) round_of = 2
      if (round_of == 0) return
      if (name(n)%section == s_none .or. name(n)%section == s_common) then
        round_of = 3
      else if (name(n)%binding == b_local) then
        round_of = 1
      end if
    end function round_of

    subroutine add_name(n)
      integer, intent(in) :: n
      integer :: string, section, last, kind, more
      integer(int64) :: value
      string = strings%length
      if (name(n)%binding == b_local) then
        call put(strings, 'l_')                      ! the linker leaves such names out
      else
        call put(strings, '_')
      end if
      if (.not. name(n)%is_known) call put(strings, start_of_name(n))
      last = name(n)%last
      if (name(n)%is_known) last = last - 1
      call put(strings, names%c(name(n)%first:last)//achar(0))
      name(n)%number = symbol
      symbol = symbol + 1
      kind = for_all
      section = 0
      more = 0
      value = 0
      if (name(n)%section == s_common) then
        value = name(n)%bytes
        more = 256*exponent_of(name(n)%alignment)
      else if (name(n)%section /= s_none) then
        kind = here
        if (name(n)%binding /= b_local) kind = here + for_all
        if (name(n)%binding == b_weak) more = 128
        if (name(n)%alignment == is_missing) kind = kind + hidden
        section = number_in_file(name(n)%section)
        value = address(section) + name(n)%place
      end if
      call put(symbols, word(string, 4)//achar(kind)//achar(section)//word(more, 2)//low_first(value, 8))
    end subroutine add_name

    subroutine apply(f)
      type(fix_record), intent(in) :: f
      associate (t => name(f%name))
        select case (f%kind)
        case (f_near)
          call set_near(f, mistake)
        case (f_optional)
          if (t%section == s_text) code%c(f%place + 1:f%place + 4) = low_first(t%place - f%number, 4)
        case (f_behind)
          if (t%section /= s_text) mistake = 'no place '//spelling(f%name)
          code%c(f%place + 1:f%place + 4) = low_first(t%place - f%place - 4, 4)
        case (f_distance)
          if (needs_symbol(f)) then
            call add_place(n_text, f%place, r_branch, f%name)
          else
            call set_branch(f%place, t%place)
          end if
        case (f_address)
          if (is_elsewhere(f%name)) then
            call make_load(f%place + 4)
            call add_place(n_text, f%place, r_got_page, f%name)
            call add_place(n_text, f%place + 4, r_got_in_page, f%name)
          else if (needs_symbol(f)) then
            call add_place(n_text, f%place, r_page, f%name)
            call add_place(n_text, f%place + 4, r_in_page, f%name)
          else
            call set_near_address(f%place, t%place)
          end if
        case (f_word)
          data%c(f%place + 1:f%place + 8) = low_first(f%number, 8)
          call add_place(n_data, f%place, r_address, f%name)
        case default
          mistake = 'a place that macOS does not have: '//spelling(f%name)
        end select
      end associate
    end subroutine apply

    subroutine add_place(section, at, type, n)
      integer, intent(in) :: section, type, n
      integer(int64), intent(in) :: at
      integer :: length, from_here
      length = merge(3, 2, type == r_address)        ! 8 or 4 bytes
      from_here = merge(1, 0, type == r_branch .or. type == r_page .or. type == r_got_page)
      call put(places(section), low_first(at, 4)//low_first(name(n)%number + ishft(int(from_here, int64), 24) + &
                                ishft(int(length, int64), 25) + ishft(1_int64, 27) + ishft(int(type, int64), 28), 4))
    end subroutine add_place
  end subroutine write_mach_o

  pure integer function number_in_file(section)
    integer, intent(in) :: section
    number_in_file = section
    if (section == s_bss) number_in_file = n_bss
  end function number_in_file

  pure integer function exponent_of(n)               ! of a power of two
    integer(int64), intent(in) :: n
    exponent_of = trailz(n)
  end function exponent_of

  pure function padded(s) result(p)
    character(len=16), intent(in) :: s
    character(len=16) :: p
    p = repeat(achar(0), 16)
    p(:len_trim(s)) = trim(s)
  end function padded

end module mach_o_writer
