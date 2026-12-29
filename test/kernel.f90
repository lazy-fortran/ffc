program test_kernel
  use test_harness
  implicit none
  character(len=:), allocatable :: build, fortos, source, chain, work
  character(len=:), allocatable :: list, hardware, input, text, program_bytes, got, hashline
  character(len=6) :: names(6)
  character(len=16) :: buffer
  integer :: status, i, first, n

  build = argument(1)
  fortos = argument(2)
  source = argument(3)
  chain = fortos//"/build/x86_64"
  work = build//"/test-work/kernel"
  names = [character(len=6) :: "seed", "a1", "a2", "f0", "f1", "kernel"]

  call run_capture("env -u MAKEFLAGS -u MAKELEVEL make -s -C "//fortos//" --no-print-directory "// &
    "--eval 'list-hardware:;@echo $(HARDWARE)' list-hardware", &
    "/dev/null", work//"/hardware", work//"/hardware.err", status)
  if (status /= 0) call fail("kernel: make list-hardware: "//read_bytes(work//"/hardware.err"))
  list = read_bytes(work//"/hardware")

  hardware = ""
  n = len(list)
  i = 1
  do while (i <= n)
    if (list(i:i) == " " .or. list(i:i) == achar(10)) then
      i = i + 1
    else
      first = i
      do while (i <= n)
        if (list(i:i) == " " .or. list(i:i) == achar(10)) exit
        i = i + 1
      end do
      hardware = hardware//read_bytes(fortos//"/"//list(first:i - 1))
    end if
  end do

  call write_bytes(work//"/in", read_bytes(chain//"/kernel.f90")//read_bytes(build//"/library.x86_64"))
  call run_capture(chain//"/starter "//build//"/fortran_to_a2", work//"/in", work//"/out", work//"/err", status)
  if (status /= 0) call fail("kernel: ffc: "//read_bytes(work//"/err"))
  text = read_bytes(work//"/out")

  input = read_bytes(source//"/program_start.a2")//read_bytes(source//"/fortran/library/memory.a2")// &
    read_bytes(source//"/fortran/library/system_call_x86_64.a2")// &
    read_bytes(source//"/fortran/library/float_state_x86_64.a2")//text//hardware
  call write_bytes(work//"/in", input)
  call run_capture(chain//"/starter "//chain//"/a2", work//"/in", work//"/kernel", work//"/err", status)
  if (status /= 0) call fail("kernel: a2: "//read_bytes(work//"/err"))
  program_bytes = read_bytes(work//"/kernel")

  call run_capture(chain//"/starter "//work//"/kernel", fortos//"/tests/kernel/session.txt", work//"/out", work//"/err", status)
  got = read_bytes(work//"/out")
  if (status /= 3) then
    write(buffer, "(i0)") status
    call fail("kernel: session: status "//trim(buffer))
  end if
  if (.not. equal_bytes(got, read_bytes(fortos//"/tests/kernel/session.out"))) call fail("kernel: session: other output")

  call write_bytes(work//"/in", read_bytes(chain//"/tape")//"build build.txt"//achar(10)// &
    "hash seed a1 a2 f0 f1 kernel"//achar(10))
  call run_capture(chain//"/starter "//work//"/kernel", work//"/in", work//"/out", work//"/err", status)
  got = read_bytes(work//"/out")
  do i = 1, 6
    call run_capture("sha256sum "//chain//"/"//trim(names(i)), "/dev/null", work//"/hash", work//"/hash.err", status)
    if (status /= 0) call fail("kernel: sha256sum "//trim(names(i)))
    hashline = read_bytes(work//"/hash")
    if (.not. contains_text(got, hashline(1:64))) call fail("kernel: "//trim(names(i))//" built in the kernel differs")
  end do

  write(buffer, "(i0)") len(program_bytes)
  print "(a)", "FortOS: kernel by ffc with "//trim(buffer)//" bytes, the same session and the same chain built inside"
end program
