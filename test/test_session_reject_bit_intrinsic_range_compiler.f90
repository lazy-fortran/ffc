! fo: dispatcher
module ffc_case_test_session_reject_bit_intrinsic_range_compiler
    implicit none
    private
    public :: case_test_session_reject_bit_intrinsic_range_compiler
    interface
        subroutine case_test_session_reject_bit_intrinsic_range_compiler()
        end subroutine case_test_session_reject_bit_intrinsic_range_compiler
    end interface
end module ffc_case_test_session_reject_bit_intrinsic_range_compiler

subroutine case_test_session_reject_bit_intrinsic_range_compiler()
    use ffc_test_support, only: scratch_path, expect_error_contains, expect_no_error
    implicit none
    save

    logical :: all_passed

    print *, '=== bit-intrinsic nonnegative-argument rejection compiler test ==='

    all_passed = .true.
    if (.not. test_btest_negative_pos_rejected()) all_passed = .false.
    if (.not. test_ibits_negative_len_rejected()) all_passed = .false.
    if (.not. test_mvbits_negative_frompos_rejected()) all_passed = .false.
    if (.not. test_valid_bit_intrinsics_accepted()) all_passed = .false.
    if (.not. test_mask_width_too_large_rejected()) all_passed = .false.
    if (.not. test_mask_width_negative_rejected()) all_passed = .false.
    if (.not. test_mask_width_full_accepted()) all_passed = .false.

    if (.not. all_passed) stop 1
    print *, 'PASS: negative bit-position/length constants rejected, ' // &
        'nonnegative bit-intrinsic calls still accepted'

contains

    logical function test_btest_negative_pos_rejected()
        ! BTEST requires POS >= 0 (gfortran: "must be nonnegative").
        character(len=*), parameter :: source = &
            'program main'//new_line('a')// &
            '  integer :: i = 42'//new_line('a')// &
            '  logical :: l'//new_line('a')// &
            '  l = btest(i, -1)'//new_line('a')// &
            '  print *, l'//new_line('a')// &
            'end program main'

        test_btest_negative_pos_rejected = expect_error_contains( &
            source, 'must be nonnegative', scratch_path('ffc_session_btest_neg_reject'))
    end function test_btest_negative_pos_rejected

    logical function test_ibits_negative_len_rejected()
        ! IBITS requires POS >= 0 and LEN >= 0.
        character(len=*), parameter :: source = &
            'program main'//new_line('a')// &
            '  integer :: i = 42, j'//new_line('a')// &
            '  j = ibits(i, 1, -1)'//new_line('a')// &
            '  print *, j'//new_line('a')// &
            'end program main'

        test_ibits_negative_len_rejected = expect_error_contains( &
            source, 'must be nonnegative', scratch_path('ffc_session_ibits_neg_reject'))
    end function test_ibits_negative_len_rejected

    logical function test_mvbits_negative_frompos_rejected()
        ! MVBITS requires FROMPOS >= 0, LEN >= 0, and TOPOS >= 0.
        character(len=*), parameter :: source = &
            'program main'//new_line('a')// &
            '  integer :: n = 42'//new_line('a')// &
            '  call mvbits(n, -1, 2, n, 3)'//new_line('a')// &
            '  print *, n'//new_line('a')// &
            'end program main'

        test_mvbits_negative_frompos_rejected = expect_error_contains( &
            source, 'must be nonnegative', scratch_path('ffc_session_mvbits_neg_reject'))
    end function test_mvbits_negative_frompos_rejected

    logical function test_valid_bit_intrinsics_accepted()
        ! Nonnegative bit positions and lengths are valid; the check must not
        ! reject them. Lowering must succeed without a nonnegative diagnostic.
        character(len=*), parameter :: source = &
            'program main'//new_line('a')// &
            '  integer :: i = 42, j'//new_line('a')// &
            '  logical :: l'//new_line('a')// &
            '  l = btest(i, 3)'//new_line('a')// &
            '  j = ibits(i, 1, 2)'//new_line('a')// &
            '  print *, l, j'//new_line('a')// &
            'end program main'

        test_valid_bit_intrinsics_accepted = expect_no_error( &
            source, scratch_path('ffc_session_bit_intrinsic_accept'))
    end function test_valid_bit_intrinsics_accepted

    logical function test_mask_width_too_large_rejected()
        ! MASKL/MASKR need I <= BIT_SIZE of the result kind (gfortran: "must
        ! be less than or equal to the BIT_SIZE"), also inside a constructor.
        character(len=*), parameter :: source = &
            'program main'//new_line('a')// &
            '  print *, maskl([33], kind=4)'//new_line('a')// &
            'end program main'

        test_mask_width_too_large_rejected = expect_error_contains(source, &
            'must be less than or equal', scratch_path('ffc_session_maskl_wide'))
    end function test_mask_width_too_large_rejected

    logical function test_mask_width_negative_rejected()
        character(len=*), parameter :: source = &
            'program main'//new_line('a')// &
            '  print *, maskr([-1])'//new_line('a')// &
            'end program main'

        test_mask_width_negative_rejected = expect_error_contains(source, &
            'must be nonnegative', scratch_path('ffc_session_maskr_negative'))
    end function test_mask_width_negative_rejected

    logical function test_mask_width_full_accepted()
        ! I = BIT_SIZE is valid for the default and an explicit KIND.
        character(len=*), parameter :: source = &
            'program main'//new_line('a')// &
            '  print *, maskl([32]), maskr(64, kind=8)'//new_line('a')// &
            'end program main'

        test_mask_width_full_accepted = expect_no_error(source, &
            scratch_path('ffc_session_mask_full'))
    end function test_mask_width_full_accepted

end subroutine case_test_session_reject_bit_intrinsic_range_compiler
