! The sources that object files, libraries and archives of ffc carry in the section .fortran
module driver_objects
  use, intrinsic :: iso_fortran_env, only: int64
  use driver_files, only: text, append, read_file, file_exists, folder_of
  implicit none
  private
  public :: sources_in

  character(len=*), parameter :: section = '.fortran'
  integer, parameter :: header_bytes = 64
  character(len=4), parameter :: mach_o = char(207)//char(250)//char(237)//char(254)

contains

  function number_at(content, at, count) result(n)   ! at: from 0
    character(len=*), intent(in) :: content
    integer(int64), intent(in) :: at
    integer, intent(in) :: count
    integer(int64) :: n
    integer :: i
    n = 0
    do i = count, 1, -1
      n = 256*n + iachar(content(at + i:at + i))
    end do
  end function number_at

  ! The contents of the sections in an object file, a library or an archive. Nothing if it has none
  subroutine sources_in(name, found, is_archive)
    character(len=*), intent(in) :: name
    type(text), allocatable, intent(out) :: found(:)
    logical, intent(out) :: is_archive
    character(len=:), allocatable :: content
    logical :: is_there
    allocate (found(0))
    is_archive = .false.
    call read_file(name, content, is_there)
    if (.not. is_there) return
    if (len(content) < 8) return
    if (content(:8) == '!<arch>'//new_line('a')) then
      is_archive = .true.
      call read_archive(content, found)
    else if (content(:8) == '!<thin>'//new_line('a')) then
      is_archive = .true.
      call read_thin_archive(name, content, found)
    else if (content(:4) == achar(127)//'ELF' .or. content(:4) == mach_o) then
      call read_object(content, found)
    end if
  end subroutine sources_in

  subroutine read_archive(content, found)
    character(len=*), intent(in) :: content
    type(text), allocatable, intent(inout) :: found(:)
    integer :: at, length, name_bytes
    at = 9
    do while (at + 60 <= len(content))
      read (content(at + 48:at + 57), *) length
      name_bytes = 0                                 ! macOS: the name can stand in front of the file
      if (content(at:at + 2) == '#1/') read (content(at + 3:at + 15), *) name_bytes
      at = at + 60
      if (length - name_bytes > header_bytes .and. .not. is_table(content(at - 60:at - 54))) then
        associate (file => content(at + name_bytes:at + length - 1))
          if (file(:4) == achar(127)//'ELF' .or. file(:4) == mach_o) call read_object(file, found)
        end associate
      end if
      at = at + length + modulo(length, 2)
    end do
  end subroutine read_archive

  function is_table(name) result(answer)             ! of an archive: the names of its members or symbols
    character(len=*), intent(in) :: name
    logical :: answer
    answer = name(:2) == '//' .or. name(:2) == '/ ' .or. name == '/SYM64/'
  end function is_table

  subroutine read_thin_archive(name, content, found)
    character(len=*), intent(in) :: name, content
    type(text), allocatable, intent(inout) :: found(:)
    character(len=:), allocatable :: names, member, object
    integer :: at, length, place, last
    logical :: is_there
    names = ''
    at = 9
    do while (at + 59 <= len(content))
      read (content(at + 48:at + 57), *) length
      if (content(at:at + 1) == '//') then
        names = content(at + 60:at + 59 + length)
      else if (.not. is_table(content(at:at + 6))) then
        member = trim(content(at:at + 15))
        if (member(1:1) == '/') then
          read (member(2:), *) place
          last = place + index(names(place + 1:), '/'//new_line('a')) - 1
          member = names(place + 1:last)
        else
          member = member(:len(member) - 1)
        end if
        if (member(1:1) /= '/') member = folder_of(name)//member
        call read_file(member, object, is_there)
        if (is_there) then
          if (len(object) > header_bytes) call read_object(object, found)
        end if
        length = 0
      end if
      at = at + 60 + length + modulo(length, 2)
    end do
  end subroutine read_thin_archive

  subroutine read_object(content, found)
    character(len=*), intent(in) :: content
    type(text), allocatable, intent(inout) :: found(:)
    integer(int64) :: table, names, entry, name, start, length
    integer :: sections, i
    if (len(content) < header_bytes) return
    if (content(:4) == mach_o) call read_mach_o(content, found)
    if (content(:4) /= achar(127)//'ELF' .or. iachar(content(5:5)) /= 2) return            ! 64 bits
    table = number_at(content, 40_int64, 8)
    sections = int(number_at(content, 60_int64, 2))
    if (table == 0 .or. table + 64_int64*sections > len(content)) return
    names = number_at(content, table + 64*number_at(content, 62_int64, 2) + 24, 8)
    do i = 1, sections - 1
      entry = table + 64_int64*i
      name = names + number_at(content, entry, 4)
      if (name + len(section) + 1 > len(content)) cycle
      if (content(name + 1:name + len(section) + 1) /= section//achar(0)) cycle
      start = number_at(content, entry + 24, 8)
      length = number_at(content, entry + 32, 8)
      call append(found, content(start + 1:start + length))
    end do
  end subroutine read_object

  subroutine read_mach_o(content, found)             ! as mach_o_writer.f90 writes it: the sections stand in the first command
    character(len=*), intent(in) :: content
    type(text), allocatable, intent(inout) :: found(:)
    integer(int64) :: entry, start, length
    integer :: i
    if (len(content) < 32 + 72) return
    do i = 1, int(number_at(content, 32_int64 + 64, 4))
      entry = 32 + 72 + 80*(i - 1)
      if (entry + 80 > len(content)) return
      if (content(entry + 1:entry + 10) /= '__fortran'//achar(0)) cycle
      start = number_at(content, entry + 48, 4)
      length = number_at(content, entry + 40, 8)
      if (start + length <= len(content)) call append(found, content(start + 1:start + length))
    end do
  end subroutine read_mach_o

end module driver_objects
