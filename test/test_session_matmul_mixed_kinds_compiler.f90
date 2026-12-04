! fo: dispatcher
module ffc_case_test_session_matmul_mixed_kinds_compiler
    implicit none
    private
    public :: case_test_session_matmul_mixed_kinds_compiler
    interface
        subroutine case_test_session_matmul_mixed_kinds_compiler()
        end subroutine case_test_session_matmul_mixed_kinds_compiler
    end interface
end module ffc_case_test_session_matmul_mixed_kinds_compiler

subroutine case_test_session_matmul_mixed_kinds_compiler()
    ! MATMUL of operands with different types computes in the type of a*b
    ! and converts to the target on assignment (F2023 16.9.135).
    use ffc_test_support, only: expect_output_matches_gfortran
    implicit none
    save

    character(len=*), parameter :: nl = new_line('a')
    character(len=*), parameter :: source = &
        'program matmul_mixed_kinds'//nl// &
        '  implicit none'//nl// &
        '  integer :: a(2, 3), ic(2, 2)'//nl// &
        '  real :: b(3, 2), c(2, 2)'//nl// &
        '  double precision :: d(3, 2), e(2, 2)'//nl// &
        '  a = reshape([1, 2, 3, 4, 5, 6], shape(a))'//nl// &
        '  b = reshape([0.5, 1.5, 2.5, 3.5, 4.5, 5.5], shape(b))'//nl// &
        '  d = reshape([0.25d0, 1.25d0, 2.25d0, 3.25d0, 4.25d0, 5.25d0], '// &
        'shape(d))'//nl// &
        '  c = matmul(a, b)'//nl// &
        '  print *, c'//nl// &
        '  e = matmul(a, d)'//nl// &
        '  print *, e'//nl// &
        '  ic = matmul(a, b)'//nl// &
        '  print *, ic'//nl// &
        'end program matmul_mixed_kinds'

    if (.not. expect_output_matches_gfortran(source, 'matmul_mixed_kinds')) &
        error stop 1
    print *, 'PASS: mixed-kind MATMUL matches gfortran'
end subroutine case_test_session_matmul_mixed_kinds_compiler
