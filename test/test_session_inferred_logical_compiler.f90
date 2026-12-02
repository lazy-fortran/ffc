! fo: dispatcher
module ffc_case_test_session_inferred_logical_compiler
    implicit none
    private
    public :: case_test_session_inferred_logical_compiler
    interface
        subroutine case_test_session_inferred_logical_compiler()
        end subroutine case_test_session_inferred_logical_compiler
    end interface
end module ffc_case_test_session_inferred_logical_compiler

subroutine case_test_session_inferred_logical_compiler()
    use ffc_test_support, only: scratch_path, expect_exit_status
    use fortfront_compiler, only: INPUT_MODE_LAZY
    implicit none
    save

    print *, '=== direct session inferred logical compiler test ==='

    ! Lazy Fortran types an undeclared variable from its first assignment.
    ! Standard Fortran types it by its first letter instead.
    if (.not. expect_exit_status( &
        'program main'//new_line('a')// &
        'flag = .true.'//new_line('a')// &
        'if (flag) stop 1'//new_line('a')// &
        'stop 0'//new_line('a')// &
        'end program main', 1, &
        scratch_path('ffc_session_inferred_logical'), INPUT_MODE_LAZY)) stop 1

    ! Lazy Fortran accepts bare true/false literals. They must enter the same
    ! typed logical lowering path as their standard .true./.false. spellings.
    if (.not. expect_exit_status( &
        'program main'//new_line('a')// &
        'flag = true'//new_line('a')// &
        'if (.not. flag) stop 1'//new_line('a')// &
        'stop 0'//new_line('a')// &
        'end program main', 0, scratch_path('ffc_session_lazy_true'), INPUT_MODE_LAZY)) &
        stop 1
    if (.not. expect_exit_status( &
        'program main'//new_line('a')// &
        'flag = false'//new_line('a')// &
        'if (flag) stop 1'//new_line('a')// &
        'stop 0'//new_line('a')// &
        'end program main', 0, scratch_path('ffc_session_lazy_false'), INPUT_MODE_LAZY)) &
        stop 1

    print *, 'PASS: inferred logical variables lower through direct LIRIC session'
end subroutine case_test_session_inferred_logical_compiler
