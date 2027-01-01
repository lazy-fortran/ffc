! The instructions of ARM64 between ffc and C, see c_calls.f90. t0 to t7 are x19 to x26. ffc has its own stack with x28, C has sp: a function of C
! gets the stack of ffc, and what C calls continues on that of C. C keeps x19 to x29 and d8 to d15.
module arm64_calls
  use, intrinsic :: iso_fortran_env, only: int64
  use buffers, only: buffer, put_text, put_byte_to, put_hexadecimal
  use assembly_calls, only: line, end_line
  use messages, only: runs_on_macos
  implicit none
  private
  public :: arm64_access, open_for_c, close_for_c, before_c, behind_c, write_arm64_power, write_arm64_function, &
            write_arm64_register_function, write_arm64_pair, write_arm64_rare, &
            write_arm64_complex_function, extend_from_c

contains

  ! Register r of C and memory at t7 + place, from -256 to 255. is_load: otherwise it is stored
  subroutine arm64_access(out, is_load, is_real, r, place)
    type(buffer), intent(inout) :: out
    logical, intent(in) :: is_load, is_real
    integer, intent(in) :: r
    integer(int64), intent(in) :: place
    integer(int64) :: n
    integer :: i
    n = 4160749568_int64                             ! stur x, [x, n]
    if (is_real) n = n + 67108864
    if (is_load) n = n + 4194304
    n = n + iand(place, 511_int64)*4096 + 26*32 + r
    do i = 1, 4
      if (i > 1) call put_byte_to(out, 32)
      call put_hexadecimal(out, ishft(n, 8 - 8*i), 2)
    end do
    call end_line(out)
  end subroutine arm64_access

  subroutine open_for_c(out)                         ! what C calls. Its registers stand at t7, and the arguments on its stack behind 160 bytes
    type(buffer), intent(inout) :: out
    call line(out, 'ff 83 02 d1')                    ! sub sp, sp, 160
    call line(out, 'f3 53 00 a9 f5 5b 01 a9 f7 63 02 a9 f9 6b 03 a9')    ! stp x19, x20, [sp] and so on to x30
    call line(out, 'fb 73 04 a9 fd 7b 05 a9')
    call line(out, 'e8 27 06 6d ea 2f 07 6d ec 37 08 6d ee 3f 09 6d')    ! stp d8, d9, [sp, 96] and so on to d15
    call line(out, 'fc 03 00 91')                    ! mov x28, sp
    call line(out, 'ff 43 40 d1')                    ! sub sp, sp, 65536: signals leave this part of the stack to ffc
    call line(out, 'stack_to t7')
  end subroutine open_for_c

  subroutine close_for_c(out)
    type(buffer), intent(inout) :: out
    call line(out, 'stack_from t7')
    call line(out, '9f 03 00 91')                    ! mov sp, x28
    call line(out, 'f3 53 40 a9 f5 5b 41 a9 f7 63 42 a9 f9 6b 43 a9')    ! ldp
    call line(out, 'fb 73 44 a9 fd 7b 45 a9')
    call line(out, 'e8 27 46 6d ea 2f 47 6d ec 37 48 6d ee 3f 49 6d')
    call line(out, 'ff 83 02 91')                    ! add sp, sp, 160
    call line(out, 'c0 03 5f d6')                    ! ret
  end subroutine close_for_c

  subroutine before_c(out)                           ! x28 is a multiple of 16. t5 keeps the stack of C
    type(buffer), intent(inout) :: out
    call line(out, 'f8 03 00 91 9f 03 00 91')        ! mov x24, sp. mov sp, x28
  end subroutine before_c

  subroutine behind_c(out)
    type(buffer), intent(inout) :: out
    call line(out, '1f 03 00 91')                    ! mov sp, x24
  end subroutine behind_c

  subroutine extend_from_c(out, bytes, is_result)    ! t0 = the lowest bytes of t0, or of x0, with their sign
    type(buffer), intent(inout) :: out
    integer, intent(in) :: bytes
    logical, intent(in) :: is_result
    if (is_result) call line(out, 'f3 03 00 aa')     ! mov x19, x0
    if (bytes == 1) call line(out, '73 1e 40 93')
    if (bytes == 2) call line(out, '73 3e 40 93')
    if (bytes == 4) call line(out, '73 7e 40 93')
  end subroutine extend_from_c

  subroutine write_arm64_function(out, name, has_order)        ! its one or two real numbers stand on the stack
    type(buffer), intent(inout) :: out
    character(len=*), intent(in) :: name             ! in C
    logical, intent(in) :: has_order                 ! or an integer and a real number
    call open_function(out)
    if (has_order) call line(out, '40 0b 40 f9 40 0f 40 fd')             ! ldr x0, [t7, 16]. ldr d0, [t7, 24]
    if (.not. has_order) call line(out, '40 0b 40 fd 41 0f 40 fd')       ! ldr d0, [t7, 16]. ldr d1, [t7, 24]
    call call_function(out, name)
    call line(out, '13 00 66 9e')                    ! fmov t0, d0
    call close_function(out)
  end subroutine write_arm64_function

  subroutine write_arm64_register_function(out, name)          ! arguments and result stay in their registers
    type(buffer), intent(inout) :: out
    character(len=*), intent(in) :: name
    call open_function(out)
    call call_function(out, name)
    call close_function(out)
  end subroutine write_arm64_register_function

  ! For each bit 0 and 32 of x0 the exact function of that lane of v0, and of v1 if it has two arguments. For the others the lane of
  ! v1. Everything else stays: v2 to v31 and the registers for whole numbers that hold values
  subroutine write_arm64_rare(out, name)
    type(buffer), intent(inout) :: out
    character(len=*), intent(in) :: name
    call line(out, 'push t7')
    call line(out, 'stack_to t7')
    call line(out, '9c 83 0b d1 9c ef 7c 92')        ! 736 bytes. v0 to v31
    call line(out, '80 07 00 ad 82 0f 01 ad 84 17 02 ad 86 1f 03 ad 88 27 04 ad 8a 2f 05 ad 8c 37 06 ad 8e 3f 07 ad')
    call line(out, '90 47 08 ad 92 4f 09 ad 94 57 0a ad 96 5f 0b ad 98 67 0c ad 9a 6f 0d ad 9c 77 0e ad 9e 7f 0f ad')
    call line(out, '89 03 08 91 23 11 00 a9 25 19 01 a9 27 21 02 a9')    ! x9 = x28 + 512. x3 to x8
    call line(out, '2a 2d 03 a9 2c 35 04 a9 2e 61 05 a9 20 31 00 f9')    ! x10 to x14, x24, x0
    call line(out, '21 09 07 a9 2f 41 08 a9 31 4d 09 a9')    ! x1, x2, x15 to x17, x19
    call line(out, '34 55 0a a9 36 5d 0b a9 39 6d 0c a9 3d 69 00 f9')             ! x20 to x23, x25, x27, x29
    call line(out, '20 01 00 36')                    ! bit 0 is not set: behind the call, which is three instructions
    call line(out, '81 03 40 f9 82 0b 40 f9 81 0b bf a9')                ! the lanes of v0 and v1 to the stack
    call put_text(out, 'call ')
    call put_text(out, name)
    call line(out, '')
    call line(out, '9c 43 00 91 93 0b 00 f9')        ! str t0, [x28, 16]
    call line(out, '80 33 41 f9 20 01 00 b6')        ! ldr x0, [x28, 608]. bit 32 is not set
    call line(out, '81 07 40 f9 82 0f 40 f9 81 0b bf a9')
    call put_text(out, 'call ')
    call put_text(out, name)
    call line(out, '')
    call line(out, '9c 43 00 91 93 0f 00 f9')
    call line(out, '80 07 c0 3d 82 0f 41 ad 84 17 42 ad 86 1f 43 ad 88 27 44 ad 8a 2f 45 ad 8c 37 46 ad 8e 3f 47 ad')
    call line(out, '90 47 48 ad 92 4f 49 ad 94 57 4a ad 96 5f 4b ad 98 67 4c ad 9a 6f 4d ad 9c 77 4e ad 9e 7f 4f ad')
    call line(out, '89 03 08 91 23 11 40 a9 25 19 41 a9 27 21 42 a9')
    call line(out, '2a 2d 43 a9 2c 35 44 a9 2e 61 45 a9')
    call line(out, '21 09 47 a9 2f 41 48 a9 31 4d 49 a9')
    call line(out, '34 55 4a a9 36 5d 4b a9 39 6d 4c a9 3d 69 40 f9')
    call close_function(out)
  end subroutine write_arm64_rare

  ! Sine and cosine of d0 to d0 and d1. macOS has a function with these registers, that of glibc stores them
  subroutine write_arm64_pair(out, is_short)
    type(buffer), intent(inout) :: out
    logical, intent(in) :: is_short
    call open_function(out)
    if (runs_on_macos) then
      if (is_short) call call_function(out, '__sincosf_stret')
      if (.not. is_short) call call_function(out, '__sincos_stret')
    else
      call line(out, '9c 43 00 d1 e0 03 1c aa 81 23 00 91')              ! sub x28, x28, 16. mov x0, x28. add x1, x28, 8
      if (is_short) call call_function(out, 'sincosf')
      if (.not. is_short) call call_function(out, 'sincos')
      if (is_short) call line(out, '80 03 40 bd 81 0b 40 bd')            ! ldr s0, [x28]. ldr s1, [x28, 8]
      if (.not. is_short) call line(out, '80 03 40 fd 81 07 40 fd')      ! ldr d0, [x28]. ldr d1, [x28, 8]
    end if
    call close_function(out)
  end subroutine write_arm64_pair

  subroutine write_arm64_complex_function(out, name) ! the addresses of the result and of the argument
    type(buffer), intent(inout) :: out
    character(len=*), intent(in) :: name
    call open_function(out)
    call line(out, '53 0f 40 f9 60 06 40 6d')
    call call_function(out, name)
    call line(out, '53 0b 40 f9 60 06 00 6d')        ! ldr t0, [t7, 16]. stp d0, d1, [t0]
    call close_function(out)
  end subroutine write_arm64_complex_function

  subroutine open_function(out)
    type(buffer), intent(inout) :: out
    call line(out, 'push t7')
    call line(out, 'stack_to t7')
    call line(out, '9c ef 7c 92')                    ! and x28, x28, -16
  end subroutine open_function

  subroutine call_function(out, name)
    type(buffer), intent(inout) :: out
    character(len=*), intent(in) :: name
    call before_c(out)
    call put_text(out, 'call_c "')
    call put_text(out, name)
    call line(out, '"')
    call behind_c(out)
  end subroutine call_function

  subroutine close_function(out)
    type(buffer), intent(inout) :: out
    call line(out, 'stack_from t7')
    call line(out, 'pop t7')
    call line(out, 'return')
  end subroutine close_function

  ! x**n as in write_power of c_calls.f90. d0: x, d1: the product, x9: n, x10: its bits
  subroutine write_arm64_power(out, is_short)
    type(buffer), intent(inout) :: out
    logical, intent(in) :: is_short
    if (is_short) then
      call line(out, '80 0b 40 bd 89 0b 40 f9 01 10 2e 1e')              ! ldr s0, [x28, 8]. ldr x9, [x28, 16]. fmov s1, 1.0
      call line(out, '3f 01 00 f1 2a a5 89 da')      ! cmp x9, 0. cneg x10, x9, lt
      call line(out, '4a 00 00 36 21 08 20 1e')      ! the last bit is 1: s1 = s1*s0
      call line(out, '4a fd 41 d3 6a 00 00 b4 00 08 20 1e fb ff ff 17')                    ! x10 = x10/2, until it is 0: s0 = s0*s0
      call line(out, '69 01 f8 b6 00 10 2e 1e 01 18 21 1e')              ! n < 0: s1 = 1/s1
      call line(out, '28 20 20 1e e1 00 00 54')      ! 0, as abs(x)**abs(n) was too large: once more with s0 = 1/x
      call line(out, '81 0b 40 bd 00 18 21 1e 01 10 2e 1e ea 03 09 cb 09 00 80 d2 f0 ff ff 17')
      call line(out, '33 00 26 1e')                  ! fmov w19, s1
    else
      call line(out, '80 07 40 fd 89 0b 40 f9 01 10 6e 1e')
      call line(out, '3f 01 00 f1 2a a5 89 da')
      call line(out, '4a 00 00 36 21 08 60 1e')
      call line(out, '4a fd 41 d3 6a 00 00 b4 00 08 60 1e fb ff ff 17')
      call line(out, '69 01 f8 b6 00 10 6e 1e 01 18 61 1e')
      call line(out, '28 20 60 1e e1 00 00 54')
      call line(out, '81 07 40 fd 00 18 61 1e 01 10 6e 1e ea 03 09 cb 09 00 80 d2 f0 ff ff 17')
      call line(out, '33 00 66 9e')
    end if
    call line(out, 'return')
  end subroutine write_arm64_power

end module arm64_calls
