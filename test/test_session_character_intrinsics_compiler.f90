! fo: dispatcher
module ffc_case_test_session_character_intrinsics_compiler
    implicit none
    private
    public :: case_test_session_character_intrinsics_compiler
    interface
        subroutine case_test_session_character_intrinsics_compiler()
        end subroutine case_test_session_character_intrinsics_compiler
    end interface
end module ffc_case_test_session_character_intrinsics_compiler

subroutine case_test_session_character_intrinsics_compiler()
    use ffc_test_support, only: scratch_path, expect_exit_status, expect_output
    implicit none
    save

    logical :: all_passed

    print *, '=== direct session character intrinsics compiler test ==='

    all_passed = .true.
    if (.not. test_len_of_deferred_after_assignment()) all_passed = .false.
    if (.not. test_len_trim_of_padded_fixed_length()) all_passed = .false.
    if (.not. test_len_of_unallocated_is_zero()) all_passed = .false.
    if (.not. test_len_of_fixed_length()) all_passed = .false.
    if (.not. test_trim_fixed_length_padded()) all_passed = .false.
    if (.not. test_trim_print()) all_passed = .false.
    if (.not. test_trim_assigned_to_deferred()) all_passed = .false.
    if (.not. test_iachar_of_literal()) all_passed = .false.
    if (.not. test_achar_iachar_roundtrip()) all_passed = .false.
    if (.not. test_achar_print()) all_passed = .false.
    if (.not. test_index_found_position()) all_passed = .false.
    if (.not. test_index_not_found_returns_zero()) all_passed = .false.
    if (.not. test_adjustl_left_justifies()) all_passed = .false.
    if (.not. test_adjustr_right_justifies()) all_passed = .false.
    if (.not. test_scan_finds_first_char_in_set()) all_passed = .false.
    if (.not. test_scan_not_found_returns_zero()) all_passed = .false.
    if (.not. test_verify_first_non_set_char()) all_passed = .false.
    if (.not. test_verify_all_in_set_returns_zero()) all_passed = .false.
    if (.not. test_repeat_builds_string()) all_passed = .false.
    if (.not. test_lexical_compare_and_new_line()) all_passed = .false.

    if (.not. all_passed) stop 1
    print *, 'PASS: len/len_trim lower through direct LIRIC session'

contains

    logical function test_len_of_deferred_after_assignment()
        character(len=*), parameter :: source = &
            'program main'//new_line('a')// &
            '  character(len=:), allocatable :: s'//new_line('a')// &
            '  s = "hello"'//new_line('a')// &
            '  stop len(s)'//new_line('a')// &
            'end program main'

        test_len_of_deferred_after_assignment = expect_exit_status( &
            source, 5, scratch_path('ffc_session_len_deferred_test'))
    end function test_len_of_deferred_after_assignment

    logical function test_len_trim_of_padded_fixed_length()
        character(len=*), parameter :: source = &
            'program main'//new_line('a')// &
            '  character(len=10) :: s'//new_line('a')// &
            '  s = "hi"'//new_line('a')// &
            '  stop len_trim(s)'//new_line('a')// &
            'end program main'

        test_len_trim_of_padded_fixed_length = expect_exit_status( &
            source, 2, scratch_path('ffc_session_len_trim_padded_test'))
    end function test_len_trim_of_padded_fixed_length

    logical function test_len_of_unallocated_is_zero()
        character(len=*), parameter :: source = &
            'program main'//new_line('a')// &
            '  character(len=:), allocatable :: s'//new_line('a')// &
            '  stop len(s)'//new_line('a')// &
            'end program main'

        test_len_of_unallocated_is_zero = expect_exit_status( &
            source, 0, scratch_path('ffc_session_len_unalloc_test'))
    end function test_len_of_unallocated_is_zero

    logical function test_len_of_fixed_length()
        character(len=*), parameter :: source = &
            'program main'//new_line('a')// &
            '  character(len=7) :: s'//new_line('a')// &
            '  s = "ab"'//new_line('a')// &
            '  stop len(s)'//new_line('a')// &
            'end program main'

        test_len_of_fixed_length = expect_exit_status( &
            source, 7, scratch_path('ffc_session_len_fixed_test'))
    end function test_len_of_fixed_length

    logical function test_trim_fixed_length_padded()
        character(len=*), parameter :: source = &
            'program main'//new_line('a')// &
            '  character(len=10) :: s'//new_line('a')// &
            '  s = "hi"'//new_line('a')// &
            '  stop len(trim(s))'//new_line('a')// &
            'end program main'

        ! trim("hi" padded to 10) has length 2
        test_trim_fixed_length_padded = expect_exit_status( &
            source, 2, scratch_path('ffc_session_trim_len_test'))
    end function test_trim_fixed_length_padded

    logical function test_trim_print()
        character(len=*), parameter :: source = &
            'program main'//new_line('a')// &
            '  character(len=10) :: s'//new_line('a')// &
            '  s = "hi"'//new_line('a')// &
            '  print *, trim(s)'//new_line('a')// &
            'end program main'

        test_trim_print = expect_output( &
            source, ' hi'//new_line('a'), scratch_path('ffc_session_trim_print_test'))
    end function test_trim_print

    logical function test_trim_assigned_to_deferred()
        character(len=*), parameter :: source = &
            'program main'//new_line('a')// &
            '  character(len=8) :: s'//new_line('a')// &
            '  character(len=:), allocatable :: t'//new_line('a')// &
            '  s = "hey"'//new_line('a')// &
            '  t = trim(s)'//new_line('a')// &
            '  stop len(t)'//new_line('a')// &
            'end program main'

        ! trim("hey" padded to 8) assigned to t; len(t) == 3
        test_trim_assigned_to_deferred = expect_exit_status( &
            source, 3, scratch_path('ffc_session_trim_assign_test'))
    end function test_trim_assigned_to_deferred

    logical function test_iachar_of_literal()
        character(len=*), parameter :: source = &
            'program main'//new_line('a')// &
            '  stop iachar("A")'//new_line('a')// &
            'end program main'

        test_iachar_of_literal = expect_exit_status( &
            source, 65, scratch_path('ffc_session_iachar_test'))
    end function test_iachar_of_literal

    logical function test_achar_iachar_roundtrip()
        character(len=*), parameter :: source = &
            'program main'//new_line('a')// &
            '  stop iachar(achar(67))'//new_line('a')// &
            'end program main'

        test_achar_iachar_roundtrip = expect_exit_status( &
            source, 67, scratch_path('ffc_session_achar_roundtrip_test'))
    end function test_achar_iachar_roundtrip

    logical function test_achar_print()
        character(len=*), parameter :: source = &
            'program main'//new_line('a')// &
            '  print *, achar(66)'//new_line('a')// &
            'end program main'

        test_achar_print = expect_output( &
            source, ' B'//new_line('a'), scratch_path('ffc_session_achar_print_test'))
    end function test_achar_print

    logical function test_index_found_position()
        character(len=*), parameter :: source = &
            'program main'//new_line('a')// &
            '  stop index("hello", "ll")'//new_line('a')// &
            'end program main'

        test_index_found_position = expect_exit_status( &
            source, 3, scratch_path('ffc_session_index_found_test'))
    end function test_index_found_position

    logical function test_index_not_found_returns_zero()
        character(len=*), parameter :: source = &
            'program main'//new_line('a')// &
            '  stop index("hello", "x")'//new_line('a')// &
            'end program main'

        test_index_not_found_returns_zero = expect_exit_status( &
            source, 0, scratch_path('ffc_session_index_notfound_test'))
    end function test_index_not_found_returns_zero

    logical function test_adjustl_left_justifies()
        ! adjustl("  hi") == "hi  "; print adds one leading space.
        character(len=*), parameter :: source = &
            'program main'//new_line('a')// &
            '  print *, adjustl("  hi")'//new_line('a')// &
            'end program main'

        test_adjustl_left_justifies = expect_output( &
            source, ' hi  '//new_line('a'), scratch_path('ffc_session_adjustl_test'))
    end function test_adjustl_left_justifies

    logical function test_adjustr_right_justifies()
        ! adjustr("hi  ") == "  hi"; print adds one leading space.
        character(len=*), parameter :: source = &
            'program main'//new_line('a')// &
            '  print *, adjustr("hi  ")'//new_line('a')// &
            'end program main'

        test_adjustr_right_justifies = expect_output( &
            source, '   hi'//new_line('a'), scratch_path('ffc_session_adjustr_test'))
    end function test_adjustr_right_justifies

    logical function test_scan_finds_first_char_in_set()
        ! scan("hello", "aeiou") == 2 ("e" is at position 2).
        character(len=*), parameter :: source = &
            'program main'//new_line('a')// &
            '  stop scan("hello", "aeiou")'//new_line('a')// &
            'end program main'
        test_scan_finds_first_char_in_set = expect_exit_status( &
            source, 2, scratch_path('ffc_session_scan_found_test'))
    end function test_scan_finds_first_char_in_set

    logical function test_scan_not_found_returns_zero()
        ! scan("xyz", "aeiou") == 0 (no vowels in "xyz").
        character(len=*), parameter :: source = &
            'program main'//new_line('a')// &
            '  stop scan("xyz", "aeiou")'//new_line('a')// &
            'end program main'
        test_scan_not_found_returns_zero = expect_exit_status( &
            source, 0, scratch_path('ffc_session_scan_notfound_test'))
    end function test_scan_not_found_returns_zero

    logical function test_verify_first_non_set_char()
        ! verify("hello", "aeiou") == 1 ("h" is not a vowel, at position 1).
        character(len=*), parameter :: source = &
            'program main'//new_line('a')// &
            '  stop verify("hello", "aeiou")'//new_line('a')// &
            'end program main'
        test_verify_first_non_set_char = expect_exit_status( &
            source, 1, scratch_path('ffc_session_verify_nonset_test'))
    end function test_verify_first_non_set_char

    logical function test_verify_all_in_set_returns_zero()
        ! verify("aei", "aeiou") == 0 (all characters are in the set).
        character(len=*), parameter :: source = &
            'program main'//new_line('a')// &
            '  stop verify("aei", "aeiou")'//new_line('a')// &
            'end program main'
        test_verify_all_in_set_returns_zero = expect_exit_status( &
            source, 0, scratch_path('ffc_session_verify_allinset_test'))
    end function test_verify_all_in_set_returns_zero

    logical function test_repeat_builds_string()
        ! repeat("ab", 3) == "ababab"; print adds one leading space.
        character(len=*), parameter :: source = &
            'program main'//new_line('a')// &
            '  print *, repeat("ab", 3)'//new_line('a')// &
            'end program main'
        test_repeat_builds_string = expect_output( &
            source, ' ababab'//new_line('a'), scratch_path('ffc_session_repeat_test'))
    end function test_repeat_builds_string

    logical function test_lexical_compare_and_new_line()
        ! LGE, LGT, LLE and LLT with blank padding, and NEW_LINE inside
        ! character expressions. Expected output is gfortran's.
        character(len=*), parameter :: source = &
            'program l2'//new_line('a')// &
            '  implicit none'//new_line('a')// &
            '  character(len=10) :: s'//new_line('a')// &
            '  character(len=:), allocatable :: t'//new_line('a')// &
            "  s = 'a' // new_line('a') // 'b'"//new_line('a')// &
            "  print '(a)', trim(s)"//new_line('a')// &
            "  t = 'x' // new_line('x')"//new_line('a')// &
            '  print *, len(t), iachar(t(2:2))'//new_line('a')// &
            "  if (llt('apple', 'banana')) print *, 'llt ok'"//new_line('a')// &
            "  if (.not. lgt('a', 'a ')) print *, 'lgt blank padding ok'"// &
            new_line('a')// &
            "  print *, lle('abc', 'abc'), lge('', 'a')"//new_line('a')// &
            'end program'

        test_lexical_compare_and_new_line = expect_output(source, &
            'a'//new_line('a')//'b'//new_line('a')// &
            '           2          10'//new_line('a')// &
            ' llt ok'//new_line('a')// &
            ' lgt blank padding ok'//new_line('a')// &
            ' T F'//new_line('a'), &
            scratch_path('ffc_char_lexical_compare_test'))
    end function test_lexical_compare_and_new_line

end subroutine case_test_session_character_intrinsics_compiler
