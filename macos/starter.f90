!> Runs a program of the chain or of ffc on macOS with ARM64, as starter.hex of fortseed does on Linux: starter PROGRAM [ARGUMENTS].
!> The table of operations has a sixth entry here, fortrt_linux_call, because a program for macOS must not call the system itself.
module program_operations
  use, intrinsic :: iso_c_binding, only: c_int, c_int8_t, c_int64_t, c_loc
  use fortrt_linux_calls, only: fortrt_linux_call
  implicit none
  private
  public :: answer, get_memory

  integer, parameter :: long = c_int64_t
  integer(c_int8_t), target :: input(65536), output(65536)
  integer(long) :: taken = 0, there = 0, held = 0    !! bytes of input and output

  interface
    function mmap(address, bytes, protection, flags, file, place) bind(c) result(r)
      import :: c_int, long
      integer(long), value :: address, bytes, place
      integer(c_int), value :: protection, flags, file
      integer(long) :: r
    end function mmap
  end interface

contains

  function get_memory(bytes) result(address)         ! -1: there is none
    integer(long), intent(in) :: bytes
    integer(long) :: address
    integer(c_int), parameter :: read_and_write = 3, private_and_empty = 4162      ! without a claim on the disk
    address = mmap(0_long, max(bytes, 1_long), read_and_write, private_and_empty, -1_c_int, 0_long)
  end function get_memory

  !> An operation of the table, for which `start` in the program below has the numbers, or a call of Linux
  function answer(number, a, b, c, d, e, f) bind(c) result(r)
    integer(long), value :: number, a, b, c, d, e, f
    integer(long) :: r
    r = a
    select case (number)
    case (4096)                                      ! read a byte
      if (taken == there) then
        there = max(linux(0_long, 0_long, address_of(input), size(input, kind=long)), 0_long)
        taken = 0
      end if
      r = -1
      if (there == 0) return
      taken = taken + 1
      r = iand(int(input(taken), long), 255_long)
    case (4097)                                      ! write a byte
      call put(a)
    case (4098)                                      ! write an error byte
      call send()
      call put(a)
      call send_to(2_long)
    case (4099)
      r = get_memory(a)
    case (4100)                                      ! stop
      call send()
      r = linux(231_long, a, 0_long, 0_long)
    case default
      if (held > 0) call send()
      r = fortrt_linux_call(number, a, b, c, d, e, f)
    end select
  end function answer

  function linux(number, a, b, c) result(r)
    integer(long), intent(in) :: number, a, b, c
    integer(long) :: r
    r = fortrt_linux_call(number, a, b, c, 0_long, 0_long, 0_long)
  end function linux

  subroutine put(a)
    integer(long), intent(in) :: a
    held = held + 1
    output(held) = int(ibits(a, 0, 8) - merge(256_long, 0_long, btest(a, 7)), c_int8_t)
    if (held == size(output)) call send()
  end subroutine put

  subroutine send()
    call send_to(1_long)
  end subroutine send

  subroutine send_to(file)
    integer(long), intent(in) :: file
    integer(long) :: done, step
    done = 0
    do while (done < held)
      step = linux(1_long, file, address_of(output) + done, held - done)
      if (step <= 0) exit
      done = done + step
    end do
    held = 0
  end subroutine send_to

  function address_of(bytes) result(address)
    integer(c_int8_t), intent(in), target :: bytes(:)
    integer(long) :: address
    address = transfer(c_loc(bytes(1)), address)
  end function address_of

end module program_operations

program starter
  use, intrinsic :: iso_c_binding, only: c_int, c_int8_t, c_int32_t, c_int64_t, c_ptr, c_null_ptr, c_f_pointer, c_f_procpointer, &
                                         c_funloc, c_null_funptr
  use, intrinsic :: iso_fortran_env, only: error_unit
  use fortrt_linux_calls, only: skipped_words
  use program_operations, only: answer, get_memory
  implicit none
  integer, parameter :: long = c_int64_t
  integer(long), parameter :: stack = 4294967296_long  ! of which only the used part becomes memory
  ! Instructions in front of the program, starter.s has their names
  integer(c_int32_t), parameter :: start(32) = [ &
    -1442839556, -1442774029, -117434782, 268435881, -117439895, 268435881, -117438871, 268435881, -117437847, 268435881, &
    -117436823, 268435913, -117435799, 268435817, -132149367, 335544339, -763232256, 335544329, -763232224, 335544327, -763232192, &
    335544325, -763232160, 335544323, -763363309, -763232128, -1441594399, 1476395177, -700514016, &
    -1442839565, -129988727, -702611168]
  abstract interface
    subroutine program_of_a2(stack_end, table, operation) bind(c)
      import :: long
      integer(long), value :: stack_end, table, operation
    end subroutine program_of_a2
  end interface
  interface
    function mprotect(address, bytes, protection) bind(c) result(r)
      import :: c_int, long
      integer(long), value :: address, bytes
      integer(c_int), value :: protection
      integer(c_int) :: r
    end function mprotect
    subroutine forget_instructions(address, bytes) bind(c, name='sys_icache_invalidate')
      import :: long
      integer(long), value :: address, bytes
    end subroutine forget_instructions
  end interface
  procedure(program_of_a2), pointer :: run
  integer(c_int8_t), pointer :: code(:)
  character(len=4096) :: name
  integer(long) :: address, bytes, stack_begin, table, operation
  integer :: unit, status
  integer(c_int8_t), allocatable :: front(:)
  call get_command_argument(1, name)
  open (newunit=unit, file=name, access='stream', form='unformatted', status='old', action='read', iostat=status)
  if (status /= 0) then
    write (error_unit, '(a)') 'cannot open '//trim(name)
    stop 127
  end if
  inquire (unit=unit, size=bytes)
  operation = transfer(c_funloc(answer), operation)
  front = [transfer(start, [0_c_int8_t]), transfer(operation, [0_c_int8_t])]
  address = get_memory(size(front) + bytes)
  stack_begin = get_memory(stack)
  table = get_memory(48_long)
  if (address == -1 .or. stack_begin == -1 .or. table == -1) stop 126
  call c_f_pointer(transfer(address, c_null_ptr), code, [size(front) + bytes])
  code(:size(front)) = front
  read (unit) code(size(front) + 1:)
  close (unit)
  status = mprotect(address, size(front) + bytes, 5_c_int)       ! read and execute
  if (status /= 0) stop 126
  call forget_instructions(address, size(front) + bytes)
  skipped_words = 1
  call c_f_procpointer(transfer(address, c_null_funptr), run)
  call run(stack_begin + stack, table, operation)
end program starter
