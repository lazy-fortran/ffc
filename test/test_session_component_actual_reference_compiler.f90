! fo: dispatcher
module ffc_case_test_session_component_actual_reference_compiler
    implicit none
    private
    public :: case_test_session_component_actual_reference_compiler
    interface
        subroutine case_test_session_component_actual_reference_compiler()
        end subroutine case_test_session_component_actual_reference_compiler
    end interface
end module ffc_case_test_session_component_actual_reference_compiler

subroutine case_test_session_component_actual_reference_compiler()
    ! A scalar component passed as an actual argument is a variable: the
    ! callee's definition reaches it and leaves the other components alone
    ! (F2023 15.5.2.4), for INTENT(OUT) and INTENT(INOUT) dummies.
    use ffc_test_support, only: expect_output_matches_gfortran
    implicit none
    save

    character(len=*), parameter :: nl = new_line('a')
    character(len=*), parameter :: source = &
        'module component_actual_m'//nl// &
        '  implicit none'//nl// &
        '  type t'//nl// &
        '    integer :: b = -1'//nl// &
        '    integer :: c = 2'//nl// &
        '    real :: r = 1.5'//nl// &
        '  end type t'//nl// &
        'contains'//nl// &
        '  subroutine set5(x)'//nl// &
        '    integer, intent(out) :: x'//nl// &
        '    x = 5'//nl// &
        '  end subroutine set5'//nl// &
        '  subroutine twice(y)'//nl// &
        '    real, intent(inout) :: y'//nl// &
        '    y = 2 * y'//nl// &
        '  end subroutine twice'//nl// &
        '  subroutine run()'//nl// &
        '    type(t) :: x'//nl// &
        '    call set5(x%b)'//nl// &
        '    call twice(x%r)'//nl// &
        '    print *, x%b, x%c, x%r'//nl// &
        '  end subroutine run'//nl// &
        'end module component_actual_m'//nl// &
        'program main'//nl// &
        '  use component_actual_m'//nl// &
        '  call run()'//nl// &
        'end program main'

    if (.not. expect_output_matches_gfortran(source, 'component_actual_reference')) &
        error stop 1
    print *, 'PASS: scalar component actuals are passed by reference'
end subroutine case_test_session_component_actual_reference_compiler
