program test_fortran
  use test_harness
  implicit none
  character(len=:), allocatable :: build, fortseed, fortrt, source, chain, work, filter
  character(len=:), allocatable :: library, library_source, start, listing, line
  character(len=:), allocatable :: path, name, src, got, whole, expected, own_path, std, checks
  character(len=:), allocatable :: paths(:)
  integer :: status, got_status, whole_status, expected_status, n, maxlen, i, passed, part, parts

  build = argument(1)
  fortseed = argument(2)
  fortrt = argument(3)
  source = argument(4)
  filter = ""
  line = argument(5)
  read (line, *) part                                ! of the programs, so that several of these run at the same time
  line = argument(6)
  read (line, *) parts
  if (command_argument_count() >= 7) filter = argument(7)
  chain = fortseed//"/build/x86_64"
  work = build//"/test-work/fortran/"//argument(5)

  library = read_bytes(build//"/library.x86_64")
  start = read_bytes(source//"/program_start.a2")//read_bytes(source//"/fortran/library/memory.a2")// &
    read_bytes(source//"/fortran/library/system_call_x86_64.a2")// &
    read_bytes(source//"/fortran/library/float_state_x86_64.a2")
  library_source = ""
  listing = read_bytes(source//"/fortran/library/files.txt")
  do i = 1, line_count(listing)
    line = line_at(listing, i)
    if (len(trim(line)) > 0) library_source = library_source//read_bytes(fortrt//"/"//trim(line))
  end do

  call run_capture("ls -1 "//source//"/../test/fortran/*.f90", "/dev/null", work//"/listing", work//"/listing.err", status)
  if (status /= 0) call fail("fortran: ls of the test programs")
  listing = read_bytes(work//"/listing")
  n = line_count(listing)
  maxlen = 0
  do i = 1, n
    line = line_at(listing, i)
    maxlen = max(maxlen, len(line))
  end do
  allocate(character(len=maxlen) :: paths(n))
  do i = 1, n
    paths(i) = line_at(listing, i)
  end do

  passed = 0
  do i = 1, n
    if (mod(i, parts) + 1 /= part) cycle
    path = trim(paths(i))
    if (len(filter) > 0) then
      if (index(path, filter) == 0) cycle
    end if
    name = basename(path)
    src = read_bytes(path)

    call translate(name//"-a", src, library, work//"/program", status)
    call run_bytes(chain//"/starter "//work//"/program", "", work, name//"-got", got_status, got)
    call translate(name//"-b", src, library_source, work//"/program.whole", status)
    call run_bytes(chain//"/starter "//work//"/program.whole", "", work, name//"-whole", whole_status, whole)
    if (got_status /= whole_status .or. .not. equal_bytes(got, whole)) &
      call fail(name//": other output if the library is translated with the program")

    own_path = path(1:len(path) - 4)//".expected"
    if (file_exists(own_path)) then
      if (got_status /= 0 .or. .not. equal_bytes(got, read_bytes(own_path))) &
        call fail(name//": differs from its expected file")
    else
      std = "f2018"
      if (len(src) >= 18) then
        if (src(1:18) == "!$fo language(gnu)") std = "gnu -fcray-pointer"
      end if
      if (index(src(1:min(len(src), 40)), "structures(dec)") > 0) std = "gnu -fdec-structure"
      if (index(src(1:min(len(src), 60)), "structures(dec) formats(old)") > 0) std = "gnu -fdec"
      checks = ""
      if (len(name) >= 14) then
        if (name(len(name) - 13:len(name)) == "_too_short.f90") checks = "-fcheck=all "
      end if
      call execute_command_line("mkdir -p "//work//"/"//name//".files")
      call run_capture("gfortran -w -fcoarray=single "//checks//"-std="//std//" -J "//work//"/"//name//".files "// &
        "-o "//work//"/"//name//".host "//path//" "//fortseed//"/tests/bytes.f90", &
        "/dev/null", work//"/"//name//".gcc.out", work//"/"//name//".gcc.err", status)
      if (status /= 0) call fail(name//": gfortran: "//read_bytes(work//"/"//name//".gcc.err"))
      call run_bytes(work//"/"//name//".host", "", work, name//"-href", expected_status, expected)
      if (got_status /= expected_status .or. .not. equal_bytes(got, expected)) &
        call fail(name//": status or output differs from gfortran")
    end if
    passed = passed + 1
  end do

  print "(a,i0,a)", "Fortran: ", passed, " programs as with gfortran, both compilers write the same text"

contains

  subroutine translate(tag, src, lib, program_file, status)
    character(len=*), intent(in) :: tag, src, lib, program_file
    integer, intent(out) :: status
    character(len=:), allocatable :: input, ours, host, code
    input = src//lib
    call run_bytes(chain//"/starter "//build//"/fortran_to_a2", input, work, tag//"-ours", status, ours)
    if (status /= 0) call fail(name//": chain fortran_to_a2: "//read_bytes(work//"/"//tag//"-ours.err"))
    call run_bytes(build//"/host-fortran_to_a2", input, work, tag//"-host", status, host)
    if (status /= 0) call fail(name//": host fortran_to_a2: "//read_bytes(work//"/"//tag//"-host.err"))
    if (.not. equal_bytes(ours, host)) call fail(name//": the compilers built with F1 and gfortran write different texts")
    call run_bytes(chain//"/starter "//chain//"/a2", start//ours, work, tag//"-a2", status, code)
    if (status /= 0) call fail(name//": a2: "//read_bytes(work//"/"//tag//"-a2.err"))
    call write_bytes(program_file, code)
  end subroutine

end program
