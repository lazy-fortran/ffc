! fo: dispatcher
module ffc_case_test_session_module_variable_dummy_shadow_compiler
    implicit none
    private
    public :: case_test_session_module_variable_dummy_shadow_compiler
    interface
        subroutine case_test_session_module_variable_dummy_shadow_compiler()
        end subroutine case_test_session_module_variable_dummy_shadow_compiler
    end interface
end module ffc_case_test_session_module_variable_dummy_shadow_compiler

subroutine case_test_session_module_variable_dummy_shadow_compiler()
    ! A module procedure's dummy x, used by its internal procedure, shadows
    ! module variable x only inside the procedure. The main program's x is
    ! still the module variable.
    use ffc_test_support, only: expect_output_matches_gfortran
    implicit none
    save

    character(len=*), parameter :: nl = new_line('a')
    character(len=*), parameter :: source = &
        'module shadow_m'//nl// &
        '  integer :: n'//nl// &
        '  integer :: x = 0'//nl// &
        'contains'//nl// &
        '  recursive subroutine s(x)'//nl// &
        '    integer, intent(inout) :: x'//nl// &
        '    if (x < n) then'//nl// &
        '      x = x + 1'//nl// &
        '      print *, ''x ='', x'//nl// &
        '      call t()'//nl// &
        '      call s(x)'//nl// &
        '    end if'//nl// &
        '  contains'//nl// &
        '    subroutine t()'//nl// &
        '      x = x + 1'//nl// &
        '      print *, x'//nl// &
        '    end subroutine t'//nl// &
        '  end subroutine s'//nl// &
        'end module shadow_m'//nl// &
        'program main'//nl// &
        '  use shadow_m'//nl// &
        '  n = 6'//nl// &
        '  x = 1'//nl// &
        '  call s(x)'//nl// &
        '  print *, ''module x ='', x'//nl// &
        'end program main'

    if (.not. expect_output_matches_gfortran(source, &
                                             'module_variable_dummy_shadow')) &
        error stop 1
    print *, 'PASS: dummy shadowing a module variable keeps both entities'
end subroutine case_test_session_module_variable_dummy_shadow_compiler
