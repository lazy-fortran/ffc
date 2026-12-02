! fo: dispatcher
module ffc_case_test_session_rank_mismatch_arg_compiler
    implicit none
    private
    public :: case_test_session_rank_mismatch_arg_compiler
    interface
        subroutine case_test_session_rank_mismatch_arg_compiler()
        end subroutine case_test_session_rank_mismatch_arg_compiler
    end interface
end module ffc_case_test_session_rank_mismatch_arg_compiler

subroutine case_test_session_rank_mismatch_arg_compiler()
    use ffc_test_support, only: scratch_path, expect_error_contains, expect_exit_status
    implicit none
    save

    logical :: all_passed

    print *, '=== rank mismatch argument compiler test ==='

    all_passed = .true.
    if (.not. test_scalar_var_to_array_dummy_rejected()) all_passed = .false.
    if (.not. test_literal_to_array_dummy_rejected()) all_passed = .false.
    if (.not. test_array_to_array_dummy_accepted()) all_passed = .false.
    if (.not. test_short_whole_array_to_explicit_shape_rejected()) all_passed = .false.
    if (.not. test_short_old_style_multi_array_rejected()) all_passed = .false.
    if (.not. test_short_explicit_interface_array_rejected()) all_passed = .false.
    if (.not. test_short_dimension_attribute_dummy_rejected()) all_passed = .false.
    if (.not. test_short_section_to_explicit_shape_rejected()) all_passed = .false.
    if (.not. test_short_array_element_to_explicit_shape_rejected()) all_passed = .false.
    if (.not. test_short_reshape_to_explicit_shape_rejected()) all_passed = .false.
    if (.not. test_array_element_with_enough_storage_accepted()) all_passed = .false.
    if (.not. test_scalar_to_scalar_dummy_accepted()) all_passed = .false.
    if (.not. test_scalar_to_assumed_rank_accepted()) all_passed = .false.

    if (.not. all_passed) stop 1
    print *, 'PASS: scalar-to-array-dummy rank mismatch rejected, valid calls run'

contains

    logical function test_scalar_var_to_array_dummy_rejected()
        ! A plain scalar variable passed where the callee declares an
        ! explicit-shape array dummy is a rank mismatch (F2018 15.5.2.4).
        character(len=*), parameter :: source = &
            'program p'//new_line('a')// &
            '  implicit none'//new_line('a')// &
            '  integer :: a'//new_line('a')// &
            '  a = 1'//new_line('a')// &
            '  call s(a)'//new_line('a')// &
            'contains'//new_line('a')// &
            '  subroutine s(x)'//new_line('a')// &
            '    integer :: x(3)'//new_line('a')// &
            '    print *, x'//new_line('a')// &
            '  end subroutine'//new_line('a')// &
            'end program p'

        test_scalar_var_to_array_dummy_rejected = expect_error_contains( &
            source, 'Rank mismatch in argument', scratch_path('ffc_session_rank_scalar'))
    end function test_scalar_var_to_array_dummy_rejected

    logical function test_literal_to_array_dummy_rejected()
        ! A scalar literal actual to an array dummy is likewise a rank mismatch.
        character(len=*), parameter :: source = &
            'program p'//new_line('a')// &
            '  implicit none'//new_line('a')// &
            '  call s(5)'//new_line('a')// &
            'contains'//new_line('a')// &
            '  subroutine s(x)'//new_line('a')// &
            '    integer :: x(3)'//new_line('a')// &
            '    print *, x'//new_line('a')// &
            '  end subroutine'//new_line('a')// &
            'end program p'

        test_literal_to_array_dummy_rejected = expect_error_contains( &
            source, 'Rank mismatch in argument', scratch_path('ffc_session_rank_literal'))
    end function test_literal_to_array_dummy_rejected

    logical function test_array_to_array_dummy_accepted()
        ! The nearest valid form: a whole array actual of matching rank to an
        ! array dummy compiles and runs.
        character(len=*), parameter :: source = &
            'program p'//new_line('a')// &
            '  implicit none'//new_line('a')// &
            '  integer :: a(3)'//new_line('a')// &
            '  a = 7'//new_line('a')// &
            '  call s(a)'//new_line('a')// &
            'contains'//new_line('a')// &
            '  subroutine s(x)'//new_line('a')// &
            '    integer :: x(3)'//new_line('a')// &
            '    print *, x(1)'//new_line('a')// &
            '  end subroutine'//new_line('a')// &
            'end program p'

        test_array_to_array_dummy_accepted = expect_exit_status( &
            source, 0, scratch_path('ffc_session_rank_array_ok'))
    end function test_array_to_array_dummy_accepted

    logical function test_short_whole_array_to_explicit_shape_rejected()
        character(len=*), parameter :: source = &
            'program p'//new_line('a')// &
            '  implicit none'//new_line('a')// &
            '  integer :: a(3)'//new_line('a')// &
            '  call s(a)'//new_line('a')// &
            'contains'//new_line('a')// &
            '  subroutine s(x)'//new_line('a')// &
            '    integer :: x(4)'//new_line('a')// &
            '  end subroutine'//new_line('a')// &
            'end program p'

        test_short_whole_array_to_explicit_shape_rejected = expect_error_contains( &
            source, 'contains too few elements', scratch_path('ffc_session_arg_short_array'))
    end function test_short_whole_array_to_explicit_shape_rejected

    logical function test_short_old_style_multi_array_rejected()
        character(len=*), parameter :: source = &
            'program p'//new_line('a')// &
            '  implicit none'//new_line('a')// &
            '  interface'//new_line('a')// &
            '    subroutine s(x)'//new_line('a')// &
            '      integer :: x(4)'//new_line('a')// &
            '    end subroutine'//new_line('a')// &
            '  end interface'//new_line('a')// &
            '  integer a(3), b(5)'//new_line('a')// &
            '  call s(a)'//new_line('a')// &
            'end program p'

        test_short_old_style_multi_array_rejected = expect_error_contains( &
            source, 'contains too few elements', &
            scratch_path('ffc_session_arg_short_old_multi'))
    end function test_short_old_style_multi_array_rejected

    logical function test_short_explicit_interface_array_rejected()
        character(len=*), parameter :: source = &
            'program p'//new_line('a')// &
            '  implicit none'//new_line('a')// &
            '  interface'//new_line('a')// &
            '    subroutine s(x)'//new_line('a')// &
            '      integer :: x(4)'//new_line('a')// &
            '    end subroutine'//new_line('a')// &
            '  end interface'//new_line('a')// &
            '  integer :: a(3)'//new_line('a')// &
            '  call s(a)'//new_line('a')// &
            'end program p'

        test_short_explicit_interface_array_rejected = expect_error_contains( &
            source, 'contains too few elements', &
            scratch_path('ffc_session_arg_short_interface'))
    end function test_short_explicit_interface_array_rejected

    logical function test_short_dimension_attribute_dummy_rejected()
        character(len=*), parameter :: source = &
            'program p'//new_line('a')// &
            '  implicit none'//new_line('a')// &
            '  interface'//new_line('a')// &
            '    subroutine s(x)'//new_line('a')// &
            '      integer, dimension(4) :: x'//new_line('a')// &
            '    end subroutine'//new_line('a')// &
            '  end interface'//new_line('a')// &
            '  integer :: a(3)'//new_line('a')// &
            '  call s(a)'//new_line('a')// &
            'end program p'

        test_short_dimension_attribute_dummy_rejected = expect_error_contains( &
            source, 'contains too few elements', &
            scratch_path('ffc_session_arg_short_dimension_attr'))
    end function test_short_dimension_attribute_dummy_rejected

    logical function test_short_section_to_explicit_shape_rejected()
        character(len=*), parameter :: source = &
            'program p'//new_line('a')// &
            '  implicit none'//new_line('a')// &
            '  integer :: b(5)'//new_line('a')// &
            '  call s(b(1:5:2))'//new_line('a')// &
            'contains'//new_line('a')// &
            '  subroutine s(x)'//new_line('a')// &
            '    integer :: x(4)'//new_line('a')// &
            '  end subroutine'//new_line('a')// &
            'end program p'

        test_short_section_to_explicit_shape_rejected = expect_error_contains( &
            source, 'contains too few elements', scratch_path('ffc_session_arg_short_section'))
    end function test_short_section_to_explicit_shape_rejected

    logical function test_short_array_element_to_explicit_shape_rejected()
        character(len=*), parameter :: source = &
            'program p'//new_line('a')// &
            '  implicit none'//new_line('a')// &
            '  integer :: b(5)'//new_line('a')// &
            '  call s(b(3))'//new_line('a')// &
            'contains'//new_line('a')// &
            '  subroutine s(x)'//new_line('a')// &
            '    integer :: x(4)'//new_line('a')// &
            '  end subroutine'//new_line('a')// &
            'end program p'

        test_short_array_element_to_explicit_shape_rejected = expect_error_contains( &
            source, 'contains too few elements', scratch_path('ffc_session_arg_short_element'))
    end function test_short_array_element_to_explicit_shape_rejected

    logical function test_short_reshape_to_explicit_shape_rejected()
        character(len=*), parameter :: source = &
            'program p'//new_line('a')// &
            '  implicit none'//new_line('a')// &
            '  integer :: a(3)'//new_line('a')// &
            '  call s(reshape(a(1:3), [2, 1]))'//new_line('a')// &
            'contains'//new_line('a')// &
            '  subroutine s(x)'//new_line('a')// &
            '    integer :: x(4)'//new_line('a')// &
            '  end subroutine'//new_line('a')// &
            'end program p'

        test_short_reshape_to_explicit_shape_rejected = expect_error_contains( &
            source, 'contains too few elements', scratch_path('ffc_session_arg_short_reshape'))
    end function test_short_reshape_to_explicit_shape_rejected

    logical function test_array_element_with_enough_storage_accepted()
        character(len=*), parameter :: source = &
            'program p'//new_line('a')// &
            '  implicit none'//new_line('a')// &
            '  integer :: b(5)'//new_line('a')// &
            '  b = [1, 2, 3, 4, 5]'//new_line('a')// &
            '  call s(b(2))'//new_line('a')// &
            'contains'//new_line('a')// &
            '  subroutine s(x)'//new_line('a')// &
            '    integer :: x(4)'//new_line('a')// &
            '    if (sum(x) /= 14) stop 1'//new_line('a')// &
            '  end subroutine'//new_line('a')// &
            'end program p'

        test_array_element_with_enough_storage_accepted = expect_exit_status( &
            source, 0, scratch_path('ffc_session_arg_element_ok'))
    end function test_array_element_with_enough_storage_accepted

    logical function test_scalar_to_scalar_dummy_accepted()
        ! A scalar actual to a scalar dummy is valid and must still run.
        character(len=*), parameter :: source = &
            'program p'//new_line('a')// &
            '  implicit none'//new_line('a')// &
            '  integer :: a'//new_line('a')// &
            '  a = 9'//new_line('a')// &
            '  call s(a)'//new_line('a')// &
            'contains'//new_line('a')// &
            '  subroutine s(x)'//new_line('a')// &
            '    integer :: x'//new_line('a')// &
            '    print *, x'//new_line('a')// &
            '  end subroutine'//new_line('a')// &
            'end program p'

        test_scalar_to_scalar_dummy_accepted = expect_exit_status( &
            source, 0, scratch_path('ffc_session_rank_scalar_ok'))
    end function test_scalar_to_scalar_dummy_accepted

    logical function test_scalar_to_assumed_rank_accepted()
        ! An assumed-rank dummy arr(..) binds to an actual of any rank, scalar
        ! included, so a scalar actual must not be flagged as a rank mismatch.
        character(len=*), parameter :: source = &
            'program p'//new_line('a')// &
            '  implicit none'//new_line('a')// &
            '  integer :: x = 1'//new_line('a')// &
            '  call sub(x)'//new_line('a')// &
            'contains'//new_line('a')// &
            '  subroutine sub(inp)'//new_line('a')// &
            '    integer, dimension(..) :: inp'//new_line('a')// &
            '  end subroutine'//new_line('a')// &
            'end program p'

        test_scalar_to_assumed_rank_accepted = expect_exit_status( &
            source, 0, scratch_path('ffc_session_rank_assumed'))
    end function test_scalar_to_assumed_rank_accepted

end subroutine case_test_session_rank_mismatch_arg_compiler
