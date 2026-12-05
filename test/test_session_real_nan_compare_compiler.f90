! fo: dispatcher
module ffc_case_test_session_real_nan_compare_compiler
    implicit none
    private
    public :: case_test_session_real_nan_compare_compiler
    interface
        subroutine case_test_session_real_nan_compare_compiler()
        end subroutine case_test_session_real_nan_compare_compiler
    end interface
end module ffc_case_test_session_real_nan_compare_compiler

subroutine case_test_session_real_nan_compare_compiler()
    ! Real /= is the unordered comparison: true when either operand is a NaN
    ! (IEEE 754 compareQuietNotEqual), in scalar and mask context.
    use ffc_test_support, only: expect_output_matches_gfortran
    implicit none
    save

    character(len=*), parameter :: nl = new_line('a')
    character(len=*), parameter :: source = &
        'program p'//nl// &
        '  real :: x, z, a(3)'//nl// &
        '  real(8) :: y'//nl// &
        '  z = 0'//nl// &
        '  x = z/z'//nl// &
        '  y = x'//nl// &
        '  a = [1.0, x, 3.0]'//nl// &
        '  print *, x /= x, x /= 1.0, y /= y, y .ne. 2d0, 1.0 /= 1.0, x == x'//nl// &
        '  print *, count(a /= a), any(a /= 1.0), merge(1, 0, a /= 3.0)'//nl// &
        'end'

    if (.not. expect_output_matches_gfortran(source, 'real_nan_compare')) &
        error stop 1
    print *, 'PASS: real /= is true for NaN operands'
end subroutine case_test_session_real_nan_compare_compiler
