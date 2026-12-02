! fo: dispatcher
module ffc_case_test_session_array_unsupported_diagnostics
    implicit none
    private
    public :: case_test_session_array_unsupported_diagnostics
    interface
        subroutine case_test_session_array_unsupported_diagnostics()
        end subroutine case_test_session_array_unsupported_diagnostics
    end interface
end module ffc_case_test_session_array_unsupported_diagnostics

subroutine case_test_session_array_unsupported_diagnostics()
    use ffc_test_support, only: scratch_path, expect_error_contains, &
        expect_cli_error_contains, expect_no_error, &
        expect_cli_no_error
    use diagnostic_gfortran_oracle, only: matches_gfortran
    implicit none
    save

    logical :: all_passed

    print *, '=== direct session array unsupported diagnostic test ==='

    all_passed = .true.
    if (.not. test_array_rank8_declaration_diagnostic()) all_passed = .false.
    if (.not. test_array_zero_extent_declaration()) all_passed = .false.
    if (.not. test_array_reversed_extent_declaration()) all_passed = .false.
    if (.not. test_noninteger_array_declaration_diagnostic()) &
        all_passed = .false.
    if (.not. test_array_assignment_target_diagnostic()) all_passed = .false.
    if (.not. test_array_expression_diagnostic()) all_passed = .false.
    if (.not. test_whole_array_expression_diagnostic()) all_passed = .false.
    if (.not. test_array_rhs_assignment_diagnostic()) all_passed = .false.
    if (.not. test_array_slice_subscript_diagnostic()) all_passed = .false.
    if (.not. test_array_real_subscript_extension()) all_passed = .false.
    if (.not. test_whole_array_assignment_target_diagnostic()) &
        all_passed = .false.
    if (.not. test_whole_array_argument_diagnostic()) all_passed = .false.
    if (.not. test_cli_array_rank8_declaration_diagnostic()) all_passed = .false.
    if (.not. test_cli_array_zero_extent_declaration()) all_passed = .false.
    if (.not. test_cli_array_reversed_extent_declaration()) all_passed = .false.
    if (.not. test_cli_noninteger_array_declaration_diagnostic()) &
        all_passed = .false.
    if (.not. test_cli_array_assignment_target_diagnostic()) all_passed = .false.
    if (.not. test_cli_array_expression_diagnostic()) all_passed = .false.
    if (.not. test_cli_array_rhs_assignment_diagnostic()) all_passed = .false.
    if (.not. test_cli_array_slice_subscript_diagnostic()) all_passed = .false.
    if (.not. test_cli_array_real_subscript_extension()) all_passed = .false.
    if (.not. test_cli_whole_array_argument_diagnostic()) all_passed = .false.

    if (.not. all_passed) stop 1
    print *, 'PASS: unsupported direct-session array features emit diagnostics'

contains

    logical function test_array_rank8_declaration_diagnostic()
        ! Ranks 1 through 7 lower; rank 8 exceeds ARRAY_MAX_RANK and stays a
        ! diagnostic.
        character(len=*), parameter :: source = &
            'program main'//new_line('a')// &
            '  integer :: values(2, 2, 2, 2, 2, 2, 2, 2)'//new_line('a')// &
            'end program main'

        test_array_rank8_declaration_diagnostic = expect_error_contains( &
            source, 'unsupported array declaration', &
            scratch_path('ffc_session_array_diagnostic_test'))
    end function test_array_rank8_declaration_diagnostic

    logical function test_array_zero_extent_declaration()
        character(len=*), parameter :: source = &
            'program main'//new_line('a')// &
            '  integer :: values(0)'//new_line('a')// &
            'end program main'

        test_array_zero_extent_declaration = expect_no_error( &
            source, &
            scratch_path('ffc_session_array_zero_test'))
    end function test_array_zero_extent_declaration

    logical function test_array_reversed_extent_declaration()
        character(len=*), parameter :: source = &
            'program main'//new_line('a')// &
            '  integer :: values(3:1)'//new_line('a')// &
            'end program main'

        test_array_reversed_extent_declaration = expect_no_error( &
            source, &
            scratch_path('ffc_session_array_reversed_test'))
    end function test_array_reversed_extent_declaration

    logical function test_noninteger_array_declaration_diagnostic()
        ! real(4) arrays are now supported; verify no diagnostic.
        character(len=*), parameter :: source = &
            'program main'//new_line('a')// &
            '  real :: values(3)'//new_line('a')// &
            '  values = 1.0'//new_line('a')// &
            '  print *, values(1)'//new_line('a')// &
            'end program main'

        test_noninteger_array_declaration_diagnostic = expect_no_error( &
            source, &
            scratch_path('ffc_session_real_array_test'))
    end function test_noninteger_array_declaration_diagnostic

    logical function test_array_assignment_target_diagnostic()
        character(len=*), parameter :: expected = &
            'unsupported array assignment target'
        character(len=*), parameter :: source = &
            'program main'//new_line('a')// &
            '  integer :: values(3)'//new_line('a')// &
            '  values(1, 1) = 1'//new_line('a')// &
            'end program main'

        test_array_assignment_target_diagnostic = &
            expect_error_contains(source, expected, &
            scratch_path('ffc_session_array_target_test'))
    end function test_array_assignment_target_diagnostic

    logical function test_array_expression_diagnostic()
        character(len=*), parameter :: source = &
            'program main'//new_line('a')// &
            '  integer :: values(3)'//new_line('a')// &
            '  print *, values(1, 1)'//new_line('a')// &
            'end program main'

        test_array_expression_diagnostic = expect_error_contains( &
            source, 'array expression', &
            scratch_path('ffc_session_array_expr_test'))
    end function test_array_expression_diagnostic

    logical function test_whole_array_expression_diagnostic()
        character(len=*), parameter :: source = &
            'program main'//new_line('a')// &
            '  integer :: values(3)'//new_line('a')// &
            '  print *, values'//new_line('a')// &
            'end program main'

        ! Whole-array list-directed print of an integer array is now supported
        ! (one element print per slot); verify it lowers without a diagnostic.
        test_whole_array_expression_diagnostic = expect_no_error( &
            source, &
            scratch_path('ffc_session_whole_array_expr_test'))
    end function test_whole_array_expression_diagnostic

    logical function test_array_rhs_assignment_diagnostic()
        character(len=*), parameter :: source = &
            'program main'//new_line('a')// &
            '  integer :: values(3)'//new_line('a')// &
            '  integer :: x'//new_line('a')// &
            '  x = values'//new_line('a')// &
            'end program main'

        test_array_rhs_assignment_diagnostic = expect_error_contains( &
            source, 'unsupported array expression', &
            scratch_path('ffc_session_array_rhs_assignment_test'))
    end function test_array_rhs_assignment_diagnostic

    logical function test_array_slice_subscript_diagnostic()
        character(len=*), parameter :: source = &
            'program main'//new_line('a')// &
            '  integer :: values(3)'//new_line('a')// &
            '  print *, values(1:2, 3:4)'//new_line('a')// &
            'end program main'

        test_array_slice_subscript_diagnostic = expect_error_contains( &
            source, 'too many subscripts', &
            scratch_path('ffc_session_array_slice_test'))
    end function test_array_slice_subscript_diagnostic

    logical function test_array_real_subscript_extension()
        character(len=*), parameter :: source = &
            'program main'//new_line('a')// &
            '  integer :: values(3), result'//new_line('a')// &
            '  values = [10,20,30]'//new_line('a')// &
            '  result = values(2.75)'//new_line('a')// &
            '  print *, result'//new_line('a')// &
            'end program main'

        test_array_real_subscript_extension = matches_gfortran( &
            source, 'real_index_api', .false.)
    end function test_array_real_subscript_extension

    logical function test_whole_array_assignment_target_diagnostic()
        character(len=*), parameter :: source = &
            'program main'//new_line('a')// &
            '  integer :: values(3)'//new_line('a')// &
            '  values = 4'//new_line('a')// &
            'end program main'

        ! Scalar broadcast to a whole integer array (values = 4) is supported;
        ! verify it lowers without a diagnostic.
        test_whole_array_assignment_target_diagnostic = expect_no_error( &
            source, &
            scratch_path('ffc_session_whole_array_assignment_test'))
    end function test_whole_array_assignment_target_diagnostic

    logical function test_whole_array_argument_diagnostic()
        character(len=*), parameter :: source = &
            'program main'//new_line('a')// &
            '  integer :: values(1)'//new_line('a')// &
            '  values(1) = 1'//new_line('a')// &
            '  call bump(values)'//new_line('a')// &
            'contains'//new_line('a')// &
            '  subroutine bump(x)'//new_line('a')// &
            '    integer :: x'//new_line('a')// &
            '    x = x + 4'//new_line('a')// &
            '  end subroutine bump'//new_line('a')// &
            'end program main'

        test_whole_array_argument_diagnostic = expect_error_contains( &
            source, 'unsupported array argument', &
            scratch_path('ffc_session_array_arg_test'))
    end function test_whole_array_argument_diagnostic

    logical function test_cli_array_rank8_declaration_diagnostic()
        character(len=*), parameter :: source = &
            'program main'//new_line('a')// &
            '  integer :: values(2, 2, 2, 2, 2, 2, 2, 2)'//new_line('a')// &
            'end program main'

        test_cli_array_rank8_declaration_diagnostic = expect_cli_error_contains( &
            source, 'unsupported array declaration', &
            scratch_path('ffc_cli_array_diagnostic_test'))
    end function test_cli_array_rank8_declaration_diagnostic

    logical function test_cli_array_zero_extent_declaration()
        character(len=*), parameter :: source = &
            'program main'//new_line('a')// &
            '  integer :: values(0)'//new_line('a')// &
            'end program main'

        test_cli_array_zero_extent_declaration = expect_cli_no_error( &
            source, &
            scratch_path('ffc_cli_array_zero_test'))
    end function test_cli_array_zero_extent_declaration

    logical function test_cli_array_reversed_extent_declaration()
        character(len=*), parameter :: source = &
            'program main'//new_line('a')// &
            '  integer :: values(3:1)'//new_line('a')// &
            'end program main'

        test_cli_array_reversed_extent_declaration = expect_cli_no_error( &
            source, &
            scratch_path('ffc_cli_array_reversed_test'))
    end function test_cli_array_reversed_extent_declaration

    logical function test_cli_noninteger_array_declaration_diagnostic()
        ! real(4) arrays are now supported; verify no diagnostic.
        character(len=*), parameter :: source = &
            'program main'//new_line('a')// &
            '  real :: values(3)'//new_line('a')// &
            '  values = 1.0'//new_line('a')// &
            '  print *, values(1)'//new_line('a')// &
            'end program main'

        test_cli_noninteger_array_declaration_diagnostic = &
            expect_cli_no_error(source, scratch_path('ffc_cli_real_array_test'))
    end function test_cli_noninteger_array_declaration_diagnostic

    logical function test_cli_array_assignment_target_diagnostic()
        character(len=*), parameter :: expected = &
            'unsupported array assignment target'
        character(len=*), parameter :: source = &
            'program main'//new_line('a')// &
            '  integer :: values(3)'//new_line('a')// &
            '  values(1, 1) = 1'//new_line('a')// &
            'end program main'

        test_cli_array_assignment_target_diagnostic = &
            expect_cli_error_contains(source, expected, &
            scratch_path('ffc_cli_array_target_test'))
    end function test_cli_array_assignment_target_diagnostic

    logical function test_cli_array_expression_diagnostic()
        character(len=*), parameter :: source = &
            'program main'//new_line('a')// &
            '  integer :: values(3)'//new_line('a')// &
            '  print *, values(1, 1)'//new_line('a')// &
            'end program main'

        test_cli_array_expression_diagnostic = expect_cli_error_contains( &
            source, 'array expression', &
            scratch_path('ffc_cli_array_expr_test'))
    end function test_cli_array_expression_diagnostic


    logical function test_cli_array_rhs_assignment_diagnostic()
        character(len=*), parameter :: source = &
            'program main'//new_line('a')// &
            '  integer :: values(3)'//new_line('a')// &
            '  integer :: x'//new_line('a')// &
            '  x = values'//new_line('a')// &
            'end program main'

        test_cli_array_rhs_assignment_diagnostic = expect_cli_error_contains( &
            source, 'unsupported array expression', &
            scratch_path('ffc_cli_array_rhs_assignment_test'))
    end function test_cli_array_rhs_assignment_diagnostic

    logical function test_cli_array_slice_subscript_diagnostic()
        character(len=*), parameter :: source = &
            'program main'//new_line('a')// &
            '  integer :: values(3)'//new_line('a')// &
            '  print *, values(1:2, 3:4)'//new_line('a')// &
            'end program main'

        test_cli_array_slice_subscript_diagnostic = expect_cli_error_contains( &
            source, 'too many subscripts', &
            scratch_path('ffc_cli_array_slice_test'))
    end function test_cli_array_slice_subscript_diagnostic

    logical function test_cli_array_real_subscript_extension()
        character(len=*), parameter :: source = &
            'program main'//new_line('a')// &
            '  integer :: values(3), result'//new_line('a')// &
            '  values = [10,20,30]'//new_line('a')// &
            '  result = values(3.25)'//new_line('a')// &
            '  print *, result'//new_line('a')// &
            'end program main'

        test_cli_array_real_subscript_extension = matches_gfortran( &
            source, 'real_index_cli', .true.)
    end function test_cli_array_real_subscript_extension


    logical function test_cli_whole_array_argument_diagnostic()
        character(len=*), parameter :: source = &
            'program main'//new_line('a')// &
            '  integer :: values(1)'//new_line('a')// &
            '  values(1) = 1'//new_line('a')// &
            '  call bump(values)'//new_line('a')// &
            'contains'//new_line('a')// &
            '  subroutine bump(x)'//new_line('a')// &
            '    integer :: x'//new_line('a')// &
            '    x = x + 4'//new_line('a')// &
            '  end subroutine bump'//new_line('a')// &
            'end program main'

        test_cli_whole_array_argument_diagnostic = expect_cli_error_contains( &
            source, 'unsupported array argument', &
            scratch_path('ffc_cli_array_arg_test'))
    end function test_cli_whole_array_argument_diagnostic

end subroutine case_test_session_array_unsupported_diagnostics
