!> make_library_parts LIBRARY PARTS: divides the interfaces of the runtime library, see library_parts.f90
program make_library_parts
  use driver_files, only: read_file, write_file, stop_with
  use library_parts, only: divide_library
  implicit none
  character(len=:), allocatable :: library
  character(len=1000) :: name(2)
  logical :: is_there
  call get_command_argument(1, name(1))
  call get_command_argument(2, name(2))
  call read_file(trim(name(1)), library, is_there)
  if (.not. is_there) call stop_with(trim(name(1))//': no such file')
  call write_file(trim(name(2)), divide_library(library))
end program make_library_parts
