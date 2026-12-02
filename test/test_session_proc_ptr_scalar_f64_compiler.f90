! fo: dispatcher
module ffc_case_test_session_proc_ptr_scalar_f64_compiler
    implicit none
    private
    public :: case_test_session_proc_ptr_scalar_f64_compiler
    interface
        subroutine case_test_session_proc_ptr_scalar_f64_compiler()
        end subroutine case_test_session_proc_ptr_scalar_f64_compiler
    end interface
end module ffc_case_test_session_proc_ptr_scalar_f64_compiler

subroutine case_test_session_proc_ptr_scalar_f64_compiler()
    use ffc_test_support, only: scratch_path, expect_output
    implicit none
    save
    character(len=1), parameter :: nl = new_line('a')
    logical :: all_passed

    all_passed = .true.

    ! A typed procedure pointer to a same-unit real(8) function must use the
    ! f64 indirect-call ABI and produce the function's actual value.
    if (.not. expect_output( &
        'program main'//nl// &
        '  implicit none'//nl// &
        '  procedure(add), pointer :: f'//nl// &
        '  real(8) :: result'//nl// &
        '  f => add'//nl// &
        '  result = f(1.0d0, 2.0d0)'//nl// &
        '  if (result /= 3.0d0) stop 1'//nl// &
        '  write(*,''(A)'') "PASS: scalar real(8) procedure pointer call"'//nl// &
        '  stop 0'//nl// &
        'contains'//nl// &
        '  real(8) function add(x, y)'//nl// &
        '    real(8), intent(in) :: x, y'//nl// &
        '    add = x + y'//nl// &
        '  end function add'//nl// &
        'end program main', &
        'PASS: scalar real(8) procedure pointer call'//nl, &
        scratch_path('ffc_session_proc_ptr_scalar_f64_test'))) all_passed = .false.

    ! PROCEDURE(add) fixes the call's interface, so the target chosen at run
    ! time is called with it (F2018 15.4.3.6).
    if (.not. expect_output( &
        'program main'//nl// &
        '  implicit none'//nl// &
        '  procedure(add), pointer :: f'//nl// &
        '  logical :: choose'//nl// &
        '  real(8) :: result'//nl// &
        '  choose = .false.'//nl// &
        '  if (choose) then'//nl// &
        '    f => add'//nl// &
        '  else'//nl// &
        '    f => other'//nl// &
        '  end if'//nl// &
        '  result = f(1.0d0, 2.0d0)'//nl// &
        '  print ''(F5.1)'', result'//nl// &
        'contains'//nl// &
        '  real(8) function add(x, y)'//nl// &
        '    real(8), intent(in) :: x, y'//nl// &
        '    add = x + y'//nl// &
        '  end function add'//nl// &
        '  real(8) function other(x, y)'//nl// &
        '    real(8), intent(in) :: x, y'//nl// &
        '    other = x - y'//nl// &
        '  end function other'//nl// &
        'end program main', &
        ' -1.0'//nl, &
        scratch_path('ffc_session_proc_ptr_scalar_f64_flow_test'))) all_passed = .false.

    if (.not. all_passed) stop 1
    print *, 'PASS: scalar real(8) procedure pointer boundary'
end subroutine case_test_session_proc_ptr_scalar_f64_compiler
