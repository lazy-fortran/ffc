! Runs a program for FortOS on Linux: fortos_loader PROGRAM. Code and memory get the addresses that they have there, and the five operations of
! its system (read a byte, write one, write one as a message, more memory, stop) become calls of Linux. The registers t0 to t7 are r8 to r15.
! Every other call of the system (int 30) answers with its own number.
program fortos_loader
  use, intrinsic :: iso_fortran_env, only: int8, int64
  use, intrinsic :: iso_c_binding, only: c_int, c_ptr, c_size_t, c_intptr_t, c_funptr, c_f_pointer, c_f_procpointer, c_associated, c_loc
  implicit none
  interface
    function mmap(place, bytes, rights, kind, file, offset) bind(c) result(r)
      import :: c_int, c_ptr, c_size_t, c_intptr_t
      integer(c_intptr_t), value :: place
      integer(c_size_t), value :: bytes
      integer(c_int), value :: rights, kind, file
      integer(c_intptr_t), value :: offset
      type(c_ptr) :: r
    end function mmap
  end interface
  abstract interface
    subroutine program_start() bind(c)
    end subroutine program_start
  end interface
  integer(int64), parameter :: code_place = int(z'8000c00000', int64), memory_place = int(z'8040000000', int64)
  integer(int64), target :: table(5), memory_end = memory_place
  integer(int8), pointer :: code(:), calls(:)
  character(len=400) :: name
  integer(int64) :: bytes, at
  integer :: unit, i
  procedure(program_start), pointer :: start
  call get_command_argument(1, name)
  open (newunit=unit, file=name, access='stream', form='unformatted', status='old', action='read')
  inquire (unit=unit, size=bytes)
  call get_memory(code_place, bytes, code)
  call get_memory(memory_place, 268435456_int64, calls)
  call get_memory(0_int64, 4096_int64, calls)
  read (unit) code
  do i = 1, size(code) - 3                           ! int 30. pop r14
    if (all(code(i:i + 3) == int([-51, 48, 65, 94], int8))) code(i:i + 1) = int(-112, int8)
  end do
  at = 0
  table(1) = here()
  call put([73, 199, 192, 255, 255, 255, 255, 195])            ! mov r8, -1. ret
  do i = 1, 2
    table(1 + i) = here()
    call put([65, 83, 65, 80, 184, 1, 0, 0, 0, 191, i, 0, 0, 0])             ! push r11. push r8. mov eax, 1. mov edi, i
    call put([72, 137, 230, 186, 1, 0, 0, 0, 15, 5, 65, 88, 65, 91, 195])    ! mov rsi, rsp. mov edx, 1. syscall. pop r8. pop r11. ret
  end do
  table(4) = here()
  call put([72, 184])                                ! mov rax, place of memory_end. mov rcx, [rax]. add [rax], r8. mov r8, rcx. ret
  call put_address(transfer(c_loc(memory_end), 0_int64))
  call put([72, 139, 8, 76, 1, 0, 73, 137, 200, 195])
  table(5) = here()
  call put([68, 137, 199, 184, 231, 0, 0, 0, 15, 5])  ! mov edi, r8d. mov eax, 231. syscall
  call c_f_procpointer(transfer(here(), c_funptr_of(0_int64)), start)
  call put([73, 184])                                ! mov r8, table. mov rax, code. jmp rax
  call put_address(transfer(c_loc(table), 0_int64))
  call put([72, 184])
  call put_address(code_place)
  call put([255, 224])
  call start()

contains

  subroutine get_memory(place, bytes, view)          ! 0: anywhere
    integer(int64), intent(in) :: place, bytes
    integer(int8), pointer, intent(out) :: view(:)
    type(c_ptr) :: found
    integer(c_int), parameter :: everything = 7, own = 2, without_file = 32, fixed = 16
    found = mmap(int(place, c_intptr_t), int(bytes, c_size_t), everything, own + without_file + merge(fixed, 0_c_int, place > 0), &
                 -1_c_int, 0_c_intptr_t)
    if (transfer(found, 0_int64) == -1) error stop 'no memory'
    call c_f_pointer(found, view, [bytes])
  end subroutine get_memory

  function here() result(place)
    integer(int64) :: place
    place = transfer(c_loc(calls(at + 1)), 0_int64)
  end function here

  subroutine put(list)
    integer, intent(in) :: list(:)
    integer :: k
    do k = 1, size(list)
      at = at + 1
      calls(at) = int(merge(list(k) - 256, list(k), list(k) > 127), int8)
    end do
  end subroutine put

  subroutine put_address(n)
    integer(int64), intent(in) :: n
    integer :: k
    call put([(int(ibits(n, 8*k, 8)), k=0, 7)])
  end subroutine put_address

  function c_funptr_of(n) result(f)
    integer(int64), intent(in) :: n
    type(c_funptr) :: f
    f = transfer(n, f)
  end function c_funptr_of
end program fortos_loader
