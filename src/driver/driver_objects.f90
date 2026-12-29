! The object files of ffc. They are ELF files for x86-64, so that ar, make and the linker of C take them, and carry the source in
! the section .fortran, because the whole program is translated at once when it is linked.
module driver_objects
  use, intrinsic :: iso_fortran_env, only: int64
  use driver_files, only: text, append, read_file, file_exists, folder_of
  implicit none
  private
  public :: object_with, sources_in

  character(len=*), parameter :: section = '.fortran'
  integer, parameter :: header_bytes = 64

contains

  function object_with(content) result(object)
    character(len=*), intent(in) :: content
    character(len=:), allocatable :: object
    character(len=*), parameter :: zero = achar(0)
    character(len=*), parameter :: names = zero//section//zero//'.note.GNU-stack'//zero//'.shstrtab'//zero
    character(len=:), allocatable :: body
    integer :: table
    body = content//names
    body = body//repeat(zero, modulo(-len(body), 8))
    table = header_bytes + len(body)
    object = achar(127)//'ELF'//bytes(2, 1)//bytes(1, 1)//bytes(1, 1)//repeat(zero, 9)//bytes(1, 2)//bytes(62, 2)//bytes(1, 4)// &
             bytes(0, 8)//bytes(0, 8)//bytes(table, 8)//bytes(0, 4)//bytes(header_bytes, 2)//bytes(0, 4)//bytes(64, 2)// &
             bytes(4, 2)//bytes(3, 2)//body// &
             repeat(zero, 64)// &
             section_entry(1, 1, header_bytes, len(content))// &
             section_entry(2 + len(section), 1, header_bytes, 0)// &
             section_entry(3 + len(section) + len('.note.GNU-stack'), 3, header_bytes + len(content), len(names))
  end function object_with

  function section_entry(name, kind, start, length) result(entry)
    integer, intent(in) :: name, kind, start, length
    character(len=:), allocatable :: entry
    entry = bytes(name, 4)//bytes(kind, 4)//bytes(0, 8)//bytes(0, 8)//bytes(start, 8)//bytes(length, 8)//bytes(0, 8)// &
            bytes(1, 8)//bytes(0, 8)
  end function section_entry

  function bytes(n, count) result(s)                 ! the lowest byte first
    integer, intent(in) :: n, count
    character(len=count) :: s
    integer :: i, rest
    rest = n
    do i = 1, count
      s(i:i) = achar(modulo(rest, 256))
      rest = rest/256
    end do
  end function bytes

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
  ! has_others: it can also have names of other compilers
  subroutine sources_in(name, found, is_archive, has_others)
    character(len=*), intent(in) :: name
    type(text), allocatable, intent(out) :: found(:)
    logical, intent(out) :: is_archive, has_others
    character(len=:), allocatable :: content
    logical :: is_there
    allocate (found(0))
    is_archive = .false.
    has_others = .true.
    call read_file(name, content, is_there)
    if (.not. is_there) return
    if (len(content) < 8) return
    if (content(:8) == '!<arch>'//new_line('a')) then
      is_archive = .true.
      call read_archive(content, found, has_others)
    else if (content(:8) == '!<thin>'//new_line('a')) then
      is_archive = .true.
      call read_thin_archive(name, content, found, has_others)
    else if (content(:4) == achar(127)//'ELF') then
      call read_object(content, found)
    end if
  end subroutine sources_in

  subroutine read_archive(content, found, has_others)
    character(len=*), intent(in) :: content
    type(text), allocatable, intent(inout) :: found(:)
    logical, intent(out) :: has_others
    integer :: at, length, before
    has_others = .false.
    at = 9
    do while (at + 60 <= len(content))
      read (content(at + 48:at + 57), *) length
      at = at + 60
      if (length > header_bytes .and. .not. is_table(content(at - 60:at - 54))) then
        before = size(found)
        if (content(at:at + 3) == achar(127)//'ELF') call read_object(content(at:at + length - 1), found)
        if (size(found) == before) has_others = .true.
      end if
      at = at + length + modulo(length, 2)
    end do
  end subroutine read_archive

  function is_table(name) result(answer)             ! of an archive: the names of its members or symbols
    character(len=*), intent(in) :: name
    logical :: answer
    answer = name(:2) == '//' .or. name(:2) == '/ ' .or. name == '/SYM64/'
  end function is_table

  subroutine read_thin_archive(name, content, found, has_others)
    character(len=*), intent(in) :: name, content
    type(text), allocatable, intent(inout) :: found(:)
    character(len=:), allocatable :: names, member, object
    logical, intent(out) :: has_others
    integer :: at, length, place, last, before
    logical :: is_there
    has_others = .false.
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
        before = size(found)
        if (is_there) then
          if (len(object) > header_bytes) call read_object(object, found)
        end if
        if (size(found) == before) has_others = .true.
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
    if (iachar(content(5:5)) /= 2) return            ! 64 bits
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

end module driver_objects
