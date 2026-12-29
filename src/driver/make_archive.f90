!> Makes the runtime library as an archive from texts for object_writer: make_archive ARCHIVE TEXT ... A line .member begins an
!> object file. If two have a name, the linker takes the first one.
program make_archive
  use, intrinsic :: iso_fortran_env, only: int64
  use driver_files, only: read_file, write_file, stop_with
  use object_writer, only: assemble, defined_names
  implicit none
  character(len=*), parameter :: border = '.member'//new_line('a')
  character(len=:), allocatable :: content, members, names, numbers, table
  integer, allocatable :: place(:)                   ! of the member with a name, from the first one
  integer :: i, at, next
  logical :: is_there

  members = ''
  names = ''
  allocate (place(0))
  do i = 2, command_argument_count()
    call read_file(argument(i), content, is_there)
    if (.not. is_there) call stop_with(argument(i)//': no such file')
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
    character(len=:), allocatable :: object, mistake
    integer :: number
    call assemble(text, '', object, mistake)
    if (mistake /= '') call stop_with(mistake)
    names = names//defined_names(number)
    place = [place, spread(len(members), 1, number)]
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
