! fo: dispatcher
module ffc_case_test_session_array_function_operand_compiler
    implicit none
    private
    public :: case_test_session_array_function_operand_compiler
    interface
        subroutine case_test_session_array_function_operand_compiler()
        end subroutine case_test_session_array_function_operand_compiler
    end interface
end module ffc_case_test_session_array_function_operand_compiler

subroutine case_test_session_array_function_operand_compiler()
    ! A function with an allocatable array result is an operand of an
    ! elementwise expression, a reduction argument, a PRINT item and the
    ! right side of an assignment to a fixed-size array. A function with a
    ! scalar result is one value whatever arrays it receives.
    use ffc_test_support, only: expect_output_matches_gfortran
    implicit none
    save

    character(len=*), parameter :: nl = new_line('a')
    character(len=*), parameter :: source = &
        'program array_function_operand'//nl// &
        '  implicit none'//nl// &
        '  real :: x(2), d(2), z(5)'//nl// &
        '  x = [1.0, 2.0]'//nl// &
        '  z = 0.0'//nl// &
        '  d = sol() - x'//nl// &
        '  print *, d, sol()'//nl// &
        '  d = 2.0 * sol()'//nl// &
        '  print *, d, sum(sol() + 1.0), maxval(sol() * x)'//nl// &
        '  d = sol()'//nl// &
        '  z = shift(z) + 1.0'//nl// &
        '  print *, d, z, scal(x)'//nl// &
        '  z = scal(x)'//nl// &
        '  print *, z'//nl// &
        'contains'//nl// &
        '  pure function sol() result(r)'//nl// &
        '    real, allocatable :: r(:)'//nl// &
        '    allocate(r(2))'//nl// &
        '    r = [3.0, 5.0]'//nl// &
        '  end function sol'//nl// &
        '  function shift(a) result(r)'//nl// &
        '    real, intent(in) :: a(:)'//nl// &
        '    real, allocatable :: r(:)'//nl// &
        '    r = a + 0.5'//nl// &
        '  end function shift'//nl// &
        '  real function scal(a)'//nl// &
        '    real, intent(in) :: a(:)'//nl// &
        '    scal = sum(a)'//nl// &
        '  end function scal'//nl// &
        'end program array_function_operand'

    if (.not. expect_output_matches_gfortran(source, 'array_function_operand')) &
        error stop 1
    print *, 'PASS: array function results as operands'
end subroutine case_test_session_array_function_operand_compiler
