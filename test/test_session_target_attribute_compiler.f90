! fo: dispatcher
module ffc_case_test_session_target_attribute_compiler
    implicit none
    private
    public :: case_test_session_target_attribute_compiler
    interface
        subroutine case_test_session_target_attribute_compiler()
        end subroutine case_test_session_target_attribute_compiler
    end interface
end module ffc_case_test_session_target_attribute_compiler

subroutine case_test_session_target_attribute_compiler()
    use ffc_test_support, only: scratch_path, expect_exit_status
    implicit none
    save

    logical :: all_passed

    print *, '=== direct session target attribute compiler test ==='

    all_passed = .true.
    if (.not. test_target_local()) all_passed = .false.
    if (.not. test_target_save()) all_passed = .false.
    if (.not. test_target_dummy()) all_passed = .false.
    if (.not. test_target_initializer()) all_passed = .false.

    if (.not. all_passed) stop 1
    print *, 'PASS: target attribute accepted and ignored'

contains

    logical function test_target_local()
        character(len=*), parameter :: source = &
            'program main'//new_line('a')// &
            '  integer, target :: x'//new_line('a')// &
            '  x = 5'//new_line('a')// &
            '  stop x'//new_line('a')// &
            'end program main'

        test_target_local = expect_exit_status( &
            source, 5, scratch_path('ffc_session_target_local_test'))
    end function test_target_local

    logical function test_target_initializer()
        character(len=*), parameter :: source = &
            'program main'//new_line('a')// &
            '  integer, target :: a = 2, b = 1'//new_line('a')// &
            '  integer, pointer :: p'//new_line('a')// &
            '  p => a'//new_line('a')// &
            '  stop p + b'//new_line('a')// &
            'end program main'

        test_target_initializer = expect_exit_status( &
            source, 3, scratch_path('ffc_session_target_init_test'))
    end function test_target_initializer

    logical function test_target_save()
        character(len=*), parameter :: source = &
            'program main'//new_line('a')// &
            '  integer, target, save :: x'//new_line('a')// &
            '  x = 6'//new_line('a')// &
            '  stop x'//new_line('a')// &
            'end program main'

        test_target_save = expect_exit_status( &
            source, 6, scratch_path('ffc_session_target_save_test'))
    end function test_target_save

    logical function test_target_dummy()
        character(len=*), parameter :: source = &
            'program main'//new_line('a')// &
            '  stop f(7)'//new_line('a')// &
            'contains'//new_line('a')// &
            '  integer function f(x)'//new_line('a')// &
            '    integer, intent(in), target :: x'//new_line('a')// &
            '    f = x'//new_line('a')// &
            '  end function f'//new_line('a')// &
            'end program main'

        test_target_dummy = expect_exit_status( &
            source, 7, scratch_path('ffc_session_target_dummy_test'))
    end function test_target_dummy

end subroutine case_test_session_target_attribute_compiler
