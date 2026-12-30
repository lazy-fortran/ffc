!> Makes the runtime library as an archive from texts for object_writer: make_archive ARCHIVE TEXT ... A line .member begins an
!> object file. A member is left out if a former one has one of its names. TEXT can also be -without=FILE,
!> whose lines are names that no member in the archive defines, or -target=aarch64-macos and so on, see object_writer.f90.
program make_archive
  use, intrinsic :: iso_fortran_env, only: int64
  use driver_files, only: read_file, write_file, stop_with
  use object_writer, only: assemble, defined_names, choose_target
  implicit none
  character(len=*), parameter :: border = '.member'//new_line('a')
  character(len=:), allocatable :: content, members, names, numbers, table, unwanted, file
  integer, allocatable :: place(:)                   ! of the member with a name, from the first one
  integer :: i, at, next
  logical :: is_there, is_macos = .false.

  members = ''
  names = ''
  unwanted = ''
  allocate (place(0))
  do i = 2, command_argument_count()
    file = argument(i)
    if (index(file, '-without=') == 1) then
      call read_file(file(10:), unwanted, is_there)
      unwanted = new_line('a')//unwanted
      cycle
    end if
    if (index(file, '-target=') == 1) then
      call choose_target(file(9:))
      is_macos = index(file, '-macos') > 0
      cycle
    end if
    call read_file(file, content, is_there)
    if (.not. is_there) call stop_with(file//': no such file')
    at = 1
    do while (at <= len(content))
      next = index(content(at + 1:), new_line('a')//border)
      if (next == 0) next = len(content) - at
      if (index(content(at:), border) == 1) then
        call add_member(content(at + len(border):at + next))
      else
        call add_member(content(at:at + next))
      end if
      at = at + next + 1
    end do
  end do
  if (is_macos) then                                 ! ranlib writes the table
    call write_file(argument(1), '!<arch>'//new_line('a')//members)
    stop
  end if
  numbers = high_first(size(place))
  do i = 1, size(place)
    numbers = numbers//high_first(8 + 60 + 4 + 4*size(place) + len(names) + modulo(len(names), 2) + place(i))
  end do
  table = numbers//names//repeat(achar(0), modulo(len(names), 2))
  call write_file(argument(1), '!<arch>'//new_line('a')//header('/', len(table))//table//members)

contains

  function argument(i) result(s)
    integer, intent(in) :: i
    character(len=:), allocatable :: s
    integer :: length
    call get_command_argument(i, length=length)
    allocate (character(len=length) :: s)
    call get_command_argument(i, s)
  end function argument

  subroutine add_member(text)
    character(len=*), intent(in) :: text
    character(len=:), allocatable :: object, mistake, own
    integer :: number, first, last
    call assemble(text, '', object, mistake)
    if (mistake /= '') call stop_with(mistake)
    own = defined_names(number)
    first = 1
    do while (first <= len(own))
      last = first + index(own(first:), achar(0)) - 2
      if (index(unwanted, new_line('a')//own(first:last)//new_line('a')) > 0) return
      if (index(achar(0)//names, achar(0)//own(first:last)//achar(0)) > 0) return
      first = last + 2
    end do
    names = names//own
    place = [place, spread(len(members), 1, number)]
    if (is_macos) then                               ! the name behind the header lets each file begin at a multiple of 8
      object = 'ffc'//achar(0)//object//repeat(achar(0), modulo(-len(object), 8))
      members = members//header('#1/4', len(object))//object
      return
    end if
    members = members//header('ffc.o/', len(object))//object//repeat(new_line('a'), modulo(len(object), 2))
  end subroutine add_member

  function header(name, length) result(s)
    character(len=*), intent(in) :: name
    integer, intent(in) :: length
    character(len=60) :: s
    write (s, '(a16, a12, a6, a6, a8, i10)') name//repeat(' ', 16), '0'//repeat(' ', 11), '0     ', '0     ', '644     ', 0
    write (s(49:58), '(i0)') length
    s(59:60) = '`'//new_line('a')
  end function header

  function high_first(n) result(s)
    integer, intent(in) :: n
    character(len=4) :: s
    integer :: i
    do i = 1, 4
      s(i:i) = char(ibits(n, 32 - 8*i, 8))
    end do
  end function high_first

end program make_archive
