! Makes an object file in the format ELF for x86-64 from a program that begins with program_start_c.a2, which the assembler has translated.
! The program is the section .text. The table of names, whose distance stands at the beginning, becomes symbols and relocations. A word
! in .bss keeps the distance to the data, .tbss is memory of each thread. If C knows variables, the data also stand in .bss.
program object_file
  use, intrinsic :: iso_fortran_env, only: int64
  use buffers, only: buffer, open_buffer, put_byte_to, put_buffer
  implicit none
  integer, parameter :: relocation_pc32 = 2, relocation_got = 9, relocation_thread = 22, relocation_64 = 1, local_symbols = 4
  integer, parameter :: header_bytes = 64, sections = 11, data_place = 64
  type(buffer) :: code, names, symbols, relocations, output, section_names
  integer :: at, kind, place, symbol_count
  integer :: start_place = -1                        ! of the procedure that a library calls when it is loaded
  integer :: section_start(sections)
  integer(int64) :: section_bytes(sections)
  integer :: first_data, data_bytes                  ! data in the program
  integer(int64) :: memory_bytes = 8                 ! in .bss
  external :: get_byte, put_byte

  call read_code()
  call open_buffer(names, 10000)
  call open_buffer(symbols, 10000)
  call open_buffer(relocations, 10000)
  call open_buffer(output, code%length + 10000)
  call open_buffer(section_names, 100)
  call put_byte_to(names, 0)
  call add_symbol(0, 0, 0)
  call add_symbol(0, 3, 1)                           ! the section .text
  call add_symbol(0, 3, 3)                           ! .bss
  call add_symbol(0, 6, 8)                           ! memory of each thread
  symbol_count = local_symbols
  at = 4 + number_at(0)
  do
    kind = byte_at(at)
    if (kind == 0) exit
    place = at + 5 + number_at(at + 1)
    at = at + 5
    call take_name()
  end do
  call write_file()

contains

  subroutine read_code()
    integer :: byte
    call open_buffer(code, 1000000)
    call get_byte(byte)
    do while (byte >= 0)
      call put_byte_to(code, byte)
      call get_byte(byte)
    end do
  end subroutine read_code

  function byte_at(position) result(byte)            ! from 0
    integer, intent(in) :: position
    integer :: byte
    byte = ichar(code%c(position + 1))
  end function byte_at

  function number_at(position) result(number)        ! 4 bytes with sign
    integer, intent(in) :: position
    integer :: number, high
    high = byte_at(position + 3)
    if (high > 127) high = high - 256
    number = byte_at(position) + 256*(byte_at(position + 1) + 256*(byte_at(position + 2) + 256*high))
  end function number_at

  subroutine put_number(b, number, bytes)            ! lowest byte first
    type(buffer), intent(inout) :: b
    integer(int64), intent(in) :: number
    integer, intent(in) :: bytes
    integer :: i
    do i = 1, bytes
      call put_byte_to(b, int(iand(ishft(number, 8 - 8*i), 255_int64)))
    end do
  end subroutine put_number

  subroutine put_plain(b, number, bytes)
    type(buffer), intent(inout) :: b
    integer, intent(in) :: number, bytes
    call put_number(b, int(number, int64), bytes)
  end subroutine put_plain

  subroutine add_symbol(name, info, section)         ! info: 16 for a name that others see, 32: that can be missing, 1 for data, 2 for a function, 3 for a section
    integer, intent(in) :: name, info, section
    call put_plain(symbols, name, 4)
    call put_plain(symbols, info, 1)
    call put_plain(symbols, 0, 1)
    call put_plain(symbols, section, 2)
    if (info == 17 .or. info == 18) then
      call put_plain(symbols, place, 8)
    else
      call put_plain(symbols, 0, 8)
    end if
    call put_plain(symbols, 0, 8)
  end subroutine add_symbol

  subroutine add_relocation(symbol, type)
    integer, intent(in) :: symbol, type
    call put_plain(relocations, place, 8)
    call put_plain(relocations, type, 4)
    call put_plain(relocations, symbol, 4)
    if (kind == 10) then
      call put_plain(relocations, data_place - 4, 8)
    else
      call put_plain(relocations, -4, 8)             ! the distance counts from the end of the 4 bytes
    end if
  end subroutine add_relocation

  subroutine take_name()
    integer :: name, offset
    name = names%length
    offset = 0
    if (kind == 9) then
      offset = number_at(at)
      at = at + 4
    end if
    do while (byte_at(at) /= 0)
      call put_byte_to(names, byte_at(at))
      at = at + 1
    end do
    at = at + 1
    if (kind == 7) then
      first_data = place
      return
    end if
    if (kind == 8) then
      data_bytes = place - first_data
      memory_bytes = data_place + data_bytes + number_at(place) + ishft(int(number_at(place + 4), int64), 32)
      if (number_at(place) < 0) memory_bytes = memory_bytes + ishft(1_int64, 32)
      return
    end if
    if (kind == 2 .or. kind == 10) then
      call add_relocation(2, relocation_pc32)
      return
    end if
    if (kind == 6) then
      start_place = place
      return
    end if
    if (kind == 4) then
      call add_relocation(3, relocation_thread)
      return
    end if
    call put_byte_to(names, 0)
    if (kind == 1 .or. kind == 5) call add_relocation(symbol_count, relocation_got)
    if (kind == 1) call add_symbol(name, 16, 0)
    if (kind == 5) call add_symbol(name, 32, 0)
    if (kind == 3) call add_symbol(name, 18, 1)
    if (kind == 9) then
      place = place - first_data + data_place + offset
      call add_symbol(name, 17, 3)
    end if
    symbol_count = symbol_count + 1
  end subroutine take_name

  ! ------ The file: header, contents of the sections, table of the sections

  subroutine add_section_name(text)
    character(len=*), intent(in) :: text
    integer :: i
    do i = 1, len(text)
      call put_byte_to(section_names, ichar(text(i:i)))
    end do
    call put_byte_to(section_names, 0)
  end subroutine add_section_name

  subroutine align()
    do while (mod(output%length, 16) /= 0)
      call put_byte_to(output, 0)
    end do
  end subroutine align

  subroutine add_contents(number, b)
    integer, intent(in) :: number
    type(buffer), intent(in) :: b
    call align()
    section_start(number) = output%length
    section_bytes(number) = b%length
    call put_buffer(output, b)
  end subroutine add_contents

  subroutine add_section(number, name, type, flags, link, info, bytes)     ! bytes: of an entry
    integer, intent(in) :: number, name, type, flags, link, info, bytes
    call put_plain(output, name, 4)
    call put_plain(output, type, 4)
    call put_plain(output, flags, 8)
    call put_plain(output, 0, 8)
    call put_plain(output, section_start(number), 8)
    call put_number(output, section_bytes(number), 8)
    call put_plain(output, link, 4)
    call put_plain(output, info, 4)
    if (type == 14) then
      call put_plain(output, 8, 8)                   ! .init_array has no gaps
    else if (number == 4) then
      call put_plain(output, data_place, 8)
    else
      call put_plain(output, 16, 8)
    end if
    call put_plain(output, bytes, 8)
  end subroutine add_section

  subroutine write_file()
    integer :: i, table
    call put_byte_to(output, 127)
    call put_plain(output, 4607045, 3)               ! ELF
    call put_plain(output, 65794, 4)                 ! 64 bits, lowest byte first, version 1
    call put_plain(output, 0, 8)
    call put_plain(output, 1, 2)                     ! to be linked
    call put_plain(output, 62, 2)                    ! x86-64
    call put_plain(output, 1, 4)
    call put_plain(output, 0, 8)
    call put_plain(output, 0, 8)
    call put_plain(output, 0, 8)                     ! place of the table, set below
    call put_plain(output, 0, 4)
    call put_plain(output, header_bytes, 2)
    call put_plain(output, 0, 4)
    call put_plain(output, 64, 2)
    call put_plain(output, sections, 2)
    call put_plain(output, 7, 2)                     ! the section with the names of the sections
    call add_section_name('')
    call add_section_name('.text')                   ! 1
    call add_section_name('.rela.text')              ! 7
    call add_section_name('.bss')                    ! 18
    call add_section_name('.symtab')                 ! 23
    call add_section_name('.strtab')                 ! 31
    call add_section_name('.note.GNU-stack')         ! 39
    call add_section_name('.shstrtab')               ! 55
    call add_section_name('.tbss')                   ! 65
    call add_section_name('.init_array')             ! 71
    call add_section_name('.rela.init_array')        ! 83
    section_start(1) = 0
    section_bytes(1) = 0
    call add_contents(2, code)
    call add_contents(3, relocations)
    section_start(4) = output%length
    section_bytes(4) = memory_bytes
    call add_contents(5, symbols)
    call add_contents(6, names)
    section_start(7) = output%length
    section_bytes(7) = 0
    call add_contents(8, section_names)
    section_start(9) = output%length
    section_bytes(9) = 768                         ! more would keep dlopen from loading a library
    call open_buffer(symbols, 100)
    if (start_place >= 0) call put_plain(symbols, 0, 8)
    call add_contents(10, symbols)
    call open_buffer(relocations, 100)
    if (start_place >= 0) then
      call put_plain(relocations, 0, 8)
      call put_plain(relocations, relocation_64, 4)
      call put_plain(relocations, 1, 4)              ! the section .text
      call put_plain(relocations, start_place, 8)
    end if
    call add_contents(11, relocations)
    call align()
    table = output%length
    call add_section(1, 0, 0, 0, 0, 0, 0)
    call add_section(2, 1, 1, 6, 0, 0, 0)            ! memory with instructions
    call add_section(3, 7, 4, 64, 4, 1, 24)
    call add_section(4, 18, 8, 3, 0, 0, 0)           ! memory that can be changed
    call add_section(5, 23, 2, 0, 5, local_symbols, 24)
    call add_section(6, 31, 3, 0, 0, 0, 0)
    call add_section(7, 39, 1, 0, 0, 0, 0)
    call add_section(8, 55, 3, 0, 0, 0, 0)
    call add_section(9, 65, 8, 1027, 0, 0, 0)        ! as much for each thread
    call add_section(10, 71, 14, 3, 0, 0, 8)
    call add_section(11, 83, 4, 64, 4, 9, 24)
    do i = 1, 4
      output%c(40 + i) = achar(int(iand(ishft(int(table, int64), 8 - 8*i), 255_int64)))
    end do
    do i = 1, output%length
      call put_byte(ichar(output%c(i)))
    end do
  end subroutine write_file

end program object_file
