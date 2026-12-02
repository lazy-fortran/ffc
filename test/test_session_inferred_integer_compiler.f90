! fo: dispatcher
module ffc_case_test_session_inferred_integer_compiler
    implicit none
    private
    public :: case_test_session_inferred_integer_compiler
    interface
        subroutine case_test_session_inferred_integer_compiler()
        end subroutine case_test_session_inferred_integer_compiler
    end interface
end module ffc_case_test_session_inferred_integer_compiler

subroutine case_test_session_inferred_integer_compiler()
    use ffc_test_support, only: scratch_path, expect_exit_status
    use fortfront_compiler, only: INPUT_MODE_LAZY
    implicit none
    save

    print *, '=== direct session inferred integer compiler test ==='

    ! Lazy Fortran types an undeclared variable from its first assignment.
    ! Standard Fortran types it by its first letter instead.
    if (.not. expect_exit_status( &
        'program main'//new_line('a')// &
        'x = 42'//new_line('a')// &
        'stop x'//new_line('a')// &
        'end program main', 42, &
        scratch_path('ffc_session_inferred_int'), INPUT_MODE_LAZY)) stop 1

    ! Inferred integer with arithmetic
    if (.not. expect_exit_status( &
        'program main'//new_line('a')// &
        'a = 10'//new_line('a')// &
        'b = 20'//new_line('a')// &
        'c = a + b'//new_line('a')// &
        'stop c'//new_line('a')// &
        'end program main', 30, &
        scratch_path('ffc_session_inferred_int_arith'), INPUT_MODE_LAZY)) stop 1

    print *, 'PASS: inferred integer variables lower through direct LIRIC session'
end subroutine case_test_session_inferred_integer_compiler
