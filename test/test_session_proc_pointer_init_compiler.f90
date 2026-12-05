! fo: dispatcher
module ffc_case_test_session_proc_pointer_init_compiler
    implicit none
    private
    public :: case_test_session_proc_pointer_init_compiler
    interface
        subroutine case_test_session_proc_pointer_init_compiler()
        end subroutine case_test_session_proc_pointer_init_compiler
    end interface
end module ffc_case_test_session_proc_pointer_init_compiler

subroutine case_test_session_proc_pointer_init_compiler()
    use ffc_test_support, only: expect_error_contains, &
        expect_output_matches_gfortran, scratch_path
    implicit none
    save

    logical :: passed

    passed = .true.
    if (.not. test_initial_targets()) passed = .false.
    if (.not. test_internal_target_rejected()) passed = .false.
    if (.not. passed) stop 1
    print *, 'PASS: procedure pointer initialization'

contains

    logical function test_initial_targets()
        character(len=*), parameter :: source = &
            'module proc_init_mod'//new_line('a')// &
            '    implicit none'//new_line('a')// &
            '    abstract interface'//new_line('a')// &
            '        integer function iface(x)'//new_line('a')// &
            '            integer, intent(in) :: x'//new_line('a')// &
            '        end function iface'//new_line('a')// &
            '    end interface'//new_line('a')// &
            '    type :: holder'//new_line('a')// &
            '        procedure(iface), pointer, nopass :: op => twice'// &
            new_line('a')// &
            '    end type holder'//new_line('a')// &
            'contains'//new_line('a')// &
            '    integer function plus_ten(x)'//new_line('a')// &
            '        integer, intent(in) :: x'//new_line('a')// &
            '        plus_ten = x + 10'//new_line('a')// &
            '    end function plus_ten'//new_line('a')// &
            '    integer function twice(x)'//new_line('a')// &
            '        integer, intent(in) :: x'//new_line('a')// &
            '        twice = 2 * x'//new_line('a')// &
            '    end function twice'//new_line('a')// &
            'end module proc_init_mod'//new_line('a')// &
            'program proc_init'//new_line('a')// &
            '    use proc_init_mod'//new_line('a')// &
            '    implicit none'//new_line('a')// &
            '    procedure(iface), pointer :: p => plus_ten'//new_line('a')// &
            '    type(holder) :: h'//new_line('a')// &
            '    print *, p(1), p(5), h%op(7)'//new_line('a')// &
            'end program proc_init'

        test_initial_targets = expect_output_matches_gfortran(source, &
            'proc_pointer_init_01')
    end function test_initial_targets

    logical function test_internal_target_rejected()
        ! F2018 C1519: an internal procedure is not a valid initial target.
        character(len=*), parameter :: source = &
            'module proc_init_bad'//new_line('a')// &
            '    implicit none'//new_line('a')// &
            'contains'//new_line('a')// &
            '    subroutine outer()'//new_line('a')// &
            '        procedure(inner), pointer :: q => inner'//new_line('a')// &
            '        call q()'//new_line('a')// &
            '    contains'//new_line('a')// &
            '        subroutine inner()'//new_line('a')// &
            '        end subroutine inner'//new_line('a')// &
            '    end subroutine outer'//new_line('a')// &
            'end module proc_init_bad'

        test_internal_target_rejected = expect_error_contains(source, &
            'invalid in procedure pointer initialization', &
            scratch_path('ffc_proc_pointer_init_internal'))
    end function test_internal_target_rejected

end subroutine case_test_session_proc_pointer_init_compiler
