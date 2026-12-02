! fo: dispatcher
module ffc_case_test_session_logical_reduction_expression_compiler
    implicit none
    private
    public :: case_test_session_logical_reduction_expression_compiler
    interface
        subroutine case_test_session_logical_reduction_expression_compiler()
        end subroutine case_test_session_logical_reduction_expression_compiler
    end interface
end module ffc_case_test_session_logical_reduction_expression_compiler

subroutine case_test_session_logical_reduction_expression_compiler()
    use ffc_test_support, only: scratch_path, expect_output
    implicit none
    save

    character(len=*), parameter :: source = &
        'program main'//new_line('a')// &
        '  real :: x(10, 10)'//new_line('a')// &
        '  x = 6.0'//new_line('a')// &
        '  if (count(abs(x - 6.0) > 1e-6) /= 0) error stop 1'//new_line('a')// &
        '  if (any(abs(x - 6.0) > 1e-6)) error stop 2'//new_line('a')// &
        '  print *, "ok"'//new_line('a')// &
        'end program main'
    ! Compound masks: comparisons joined by .and./.or., integer arithmetic
    ! operands and a real scalar against an integer array (expected output
    ! from gfortran).
    character(len=*), parameter :: compound_source = &
        'program main'//new_line('a')// &
        '  real(8) :: r(2,3)'//new_line('a')// &
        '  integer :: a(6), b(6), lo'//new_line('a')// &
        '  r = reshape([0.1d0, 0.7d0, 0.3d0, 0.9d0, 0.5d0, 0.2d0], [2,3])'// &
        new_line('a')// &
        '  a = [1,2,3,4,5,6]'//new_line('a')// &
        '  b = [6,5,4,3,2,1]'//new_line('a')// &
        '  lo = 2'//new_line('a')// &
        '  print *, all(r > 0.0d0 .and. r < 1.0d0), '// &
        'any(r > 0.8d0 .and. r < 0.85d0)'//new_line('a')// &
        '  print *, count(a > lo .and. b > lo), count(a < 2 .or. b < 2)'// &
        new_line('a')// &
        '  print *, count(.not. (a > 3) .and. b > 4), count(a + b == 7), '// &
        'count(a > 2.5)'//new_line('a')// &
        'end program main'

    if (.not. expect_output(source, ' ok'//new_line('a'), &
            scratch_path('ffc_session_logical_reduction_expression_test'))) stop 1
    if (.not. expect_output(compound_source, &
            ' T F'//new_line('a')// &
            '           2           2'//new_line('a')// &
            '           2           6           4'//new_line('a'), &
            scratch_path('ffc_session_logical_reduction_compound_test'))) stop 1
end subroutine case_test_session_logical_reduction_expression_compiler
