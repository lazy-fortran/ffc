! fo: dispatcher
module ffc_case_test_session_dimension_statement_compiler
    implicit none
    private
    public :: case_test_session_dimension_statement_compiler
    interface
        subroutine case_test_session_dimension_statement_compiler()
        end subroutine case_test_session_dimension_statement_compiler
    end interface
end module ffc_case_test_session_dimension_statement_compiler

subroutine case_test_session_dimension_statement_compiler()
    use ffc_test_support, only: scratch_path, expect_exit_status
    use fortfront_compiler, only: INPUT_MODE_LAZY
    implicit none
    save

    print *, '=== DIMENSION statement separate from type declaration ==='

    ! A bare DIMENSION statement carries the array shape while a separate typed
    ! declaration names the type. FortFront emits the two as distinct nodes;
    ! ffc merges the shape onto the typed declaration instead of failing the
    ! shapeless attribute statement as an unsupported scalar type.
    if (.not. expect_exit_status( &
        'program p'//new_line('a')// &
        '    dimension arr(3)'//new_line('a')// &
        '    double precision arr'//new_line('a')// &
        '    arr(1) = 1.5d0'//new_line('a')// &
        '    arr(2) = 2.5d0'//new_line('a')// &
        '    arr(3) = arr(1) + arr(2)'//new_line('a')// &
        '    if (abs(arr(3) - 4.0d0) > 1.0d-9) error stop'//new_line('a')// &
        'end program', 0, &
        scratch_path('ffc_session_dimension_statement_test'))) stop 1

    ! A standalone DIMENSION also supplies the only declaration. Its implicit
    ! real array must be materialized when the executable body becomes active;
    ! gfortran accepts this standard source and exits normally (#2848).
    if (.not. expect_exit_status( &
        'dimension values(5)'//new_line('a')// &
        'values(1) = 1.0'//new_line('a')// &
        'end', 0, scratch_path('ffc_session_dimension_statement_implicit_test'), &
        INPUT_MODE_LAZY)) stop 1

    print *, 'PASS: DIMENSION statement merges with typed declaration'
end subroutine case_test_session_dimension_statement_compiler
