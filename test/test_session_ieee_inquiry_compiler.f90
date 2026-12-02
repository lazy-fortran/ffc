! fo: dispatcher
module ffc_case_test_session_ieee_inquiry_compiler
    implicit none
    private
    public :: case_test_session_ieee_inquiry_compiler
    interface
        subroutine case_test_session_ieee_inquiry_compiler()
        end subroutine case_test_session_ieee_inquiry_compiler
    end interface
end module ffc_case_test_session_ieee_inquiry_compiler

subroutine case_test_session_ieee_inquiry_compiler()
    use ffc_test_support, only: expect_output_matches_gfortran
    implicit none
    save

    ! tiny4 is a real(4) subnormal and must not be classified as a normal
    ! double. -y must be -0.0 for IEEE_SIGNBIT and IEEE_IS_NEGATIVE.
    character(len=*), parameter :: source = &
        'program main'//new_line('a')// &
        '  use, intrinsic :: ieee_arithmetic'//new_line('a')// &
        '  implicit none'//new_line('a')// &
        '  real :: x, z, tiny4'//new_line('a')// &
        '  real(8) :: d, y, nan8, inf8, nz8'//new_line('a')// &
        '  x = 1.5'//new_line('a')// &
        '  z = 0.0'//new_line('a')// &
        '  tiny4 = tiny(1.0) / 4.0'//new_line('a')// &
        '  d = -2.0d0'//new_line('a')// &
        '  y = 0.0d0'//new_line('a')// &
        '  nan8 = ieee_value(1.0d0, ieee_quiet_nan)'//new_line('a')// &
        '  inf8 = huge(1.0d0)'//new_line('a')// &
        '  inf8 = inf8 * 10.0d0'//new_line('a')// &
        '  nz8 = -y'//new_line('a')// &
        '  print *, ieee_is_finite(x), ieee_is_finite(inf8), '// &
        'ieee_is_finite(nan8)'//new_line('a')// &
        '  print *, ieee_is_negative(d), ieee_is_negative(nan8), '// &
        'ieee_is_negative(nz8)'//new_line('a')// &
        '  print *, ieee_is_normal(x), ieee_is_normal(tiny4), '// &
        'ieee_is_normal(z)'//new_line('a')// &
        '  print *, ieee_signbit(nz8), ieee_signbit(-z), ieee_signbit(x)'// &
        new_line('a')// &
        '  print *, ieee_unordered(x, x), ieee_unordered(d, nan8)'// &
        new_line('a')// &
        '  print *, ieee_support_nan(x), ieee_support_inf(d), '// &
        'ieee_support_datatype(x)'//new_line('a')// &
        '  if (.not. ieee_is_finite(d)) error stop 1'//new_line('a')// &
        '  if (ieee_is_normal(tiny4)) error stop 2'//new_line('a')// &
        'end program main'

    if (.not. expect_output_matches_gfortran(source, 'ieee_inquiry')) stop 1
    print *, 'PASS: IEEE_ARITHMETIC logical inquiries match gfortran'
end subroutine case_test_session_ieee_inquiry_compiler
