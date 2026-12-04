! fo: dispatcher
module ffc_case_test_session_array_intrinsics_compiler
    implicit none
    private
    public :: case_test_session_array_intrinsics_compiler
    interface
        subroutine case_test_session_array_intrinsics_compiler()
        end subroutine case_test_session_array_intrinsics_compiler
    end interface
end module ffc_case_test_session_array_intrinsics_compiler

subroutine case_test_session_array_intrinsics_compiler()
    use ffc_test_support, only: scratch_path, expect_output, expect_exit_status, &
        expect_output_matches_gfortran
    implicit none
    save

    logical :: all_passed

    print *, '=== direct session array intrinsic compiler test ==='

    all_passed = .true.
    if (.not. test_rank2_array_intrinsics()) all_passed = .false.
    if (.not. test_lbound_default_lower()) all_passed = .false.
    if (.not. test_lbound_nondefault_lower()) all_passed = .false.
    if (.not. test_ubound_default()) all_passed = .false.
    if (.not. test_ubound_nondefault()) all_passed = .false.
    if (.not. test_count_true_elements()) all_passed = .false.
    if (.not. test_any_returns_nonzero()) all_passed = .false.
    if (.not. test_any_all_false_returns_zero()) all_passed = .false.
    if (.not. test_all_all_true()) all_passed = .false.
    if (.not. test_all_mixed_returns_zero()) all_passed = .false.
    if (.not. test_maxloc_integer_dim()) all_passed = .false.
    if (.not. test_minloc_integer_dim()) all_passed = .false.
    if (.not. test_maxloc_real_first_tie()) all_passed = .false.
    if (.not. test_minloc_with_mask()) all_passed = .false.
    if (.not. test_whole_bounds_and_shape_arrays()) all_passed = .false.
    if (.not. test_print_array_valued_intrinsics()) all_passed = .false.
    if (.not. test_large_array_reductions()) all_passed = .false.
    if (.not. test_print_masked_reductions()) all_passed = .false.
    if (.not. test_print_matmul()) all_passed = .false.

    if (.not. all_passed) stop 1
    print *, 'PASS: array intrinsics lower through direct LIRIC'

contains

    logical function test_rank2_array_intrinsics()
        character(len=*), parameter :: source = &
            'program main'//new_line('a')// &
            '  integer :: a(1:2, 1:2)'//new_line('a')// &
            '  integer :: r(1:4)'//new_line('a')// &
            '  integer :: w(1:4)'//new_line('a')// &
            '  integer :: s'//new_line('a')// &
            '  integer :: dims(2)'//new_line('a')// &
            '  a = [1, 2, 3, 4]'//new_line('a')// &
            '  w = [1, 1, 1, 1]'//new_line('a')// &
            '  dims = shape(a)'//new_line('a')// &
            '  print *, dims(1)'//new_line('a')// &
            '  print *, dims(2)'//new_line('a')// &
            '  print *, size(a)'//new_line('a')// &
            '  print *, sum(a)'//new_line('a')// &
            '  print *, maxval(a)'//new_line('a')// &
            '  print *, minval(a)'//new_line('a')// &
            '  r = reshape(a, [4])'//new_line('a')// &
            '  s = dot_product(r, w)'//new_line('a')// &
            '  print *, r(1)'//new_line('a')// &
            '  print *, r(4)'//new_line('a')// &
            '  print *, s'//new_line('a')// &
            'end program main'

        test_rank2_array_intrinsics = expect_output( &
            source, '           2'//new_line('a')// &
            '           2'//new_line('a')// &
            '           4'//new_line('a')// &
            '          10'//new_line('a')// &
            '           4'//new_line('a')// &
            '           1'//new_line('a')// &
            '           1'//new_line('a')// &
            '           4'//new_line('a')// &
            '          10'//new_line('a'), &
            scratch_path('ffc_session_array_intrinsics_test'))
    end function test_rank2_array_intrinsics

    logical function test_lbound_default_lower()
        ! lbound(a, 1) on a(5) is 1 (default lower bound).
        character(len=*), parameter :: source = &
            'program main'//new_line('a')// &
            '  integer :: a(5)'//new_line('a')// &
            '  stop lbound(a, 1)'//new_line('a')// &
            'end program main'
        test_lbound_default_lower = expect_exit_status( &
            source, 1, scratch_path('ffc_session_lbound_default_test'))
    end function test_lbound_default_lower

    logical function test_lbound_nondefault_lower()
        ! lbound(a, 1) on a(3:7) is 3.
        character(len=*), parameter :: source = &
            'program main'//new_line('a')// &
            '  integer :: a(3:7)'//new_line('a')// &
            '  stop lbound(a, 1)'//new_line('a')// &
            'end program main'
        test_lbound_nondefault_lower = expect_exit_status( &
            source, 3, scratch_path('ffc_session_lbound_nondefault_test'))
    end function test_lbound_nondefault_lower

    logical function test_ubound_default()
        ! ubound(a, 1) on a(5) is 5.
        character(len=*), parameter :: source = &
            'program main'//new_line('a')// &
            '  integer :: a(5)'//new_line('a')// &
            '  stop ubound(a, 1)'//new_line('a')// &
            'end program main'
        test_ubound_default = expect_exit_status( &
            source, 5, scratch_path('ffc_session_ubound_default_test'))
    end function test_ubound_default

    logical function test_ubound_nondefault()
        ! ubound(a, 1) on a(3:7) is 7.
        character(len=*), parameter :: source = &
            'program main'//new_line('a')// &
            '  integer :: a(3:7)'//new_line('a')// &
            '  stop ubound(a, 1)'//new_line('a')// &
            'end program main'
        test_ubound_nondefault = expect_exit_status( &
            source, 7, scratch_path('ffc_session_ubound_nondefault_test'))
    end function test_ubound_nondefault

    logical function test_count_true_elements()
        ! count(mask) with 3 true elements in a 4-element logical array.
        character(len=*), parameter :: source = &
            'program main'//new_line('a')// &
            '  logical :: mask(4)'//new_line('a')// &
            '  mask = [.true., .false., .true., .true.]'//new_line('a')// &
            '  stop count(mask)'//new_line('a')// &
            'end program main'
        test_count_true_elements = expect_exit_status( &
            source, 3, scratch_path('ffc_session_count_test'))
    end function test_count_true_elements

    logical function test_any_returns_nonzero()
        ! any(mask) returns true when at least one element is true.
        character(len=*), parameter :: source = &
            'program main'//new_line('a')// &
            '  logical :: mask(3)'//new_line('a')// &
            '  mask = [.false., .true., .false.]'//new_line('a')// &
            '  stop any(mask)'//new_line('a')// &
            'end program main'
        ! stop exits with 1 (any returns nonzero OR of elements).
        test_any_returns_nonzero = expect_exit_status( &
            source, 1, scratch_path('ffc_session_any_nonzero_test'))
    end function test_any_returns_nonzero

    logical function test_any_all_false_returns_zero()
        ! any(mask) returns false when all elements are false.
        character(len=*), parameter :: source = &
            'program main'//new_line('a')// &
            '  logical :: mask(3)'//new_line('a')// &
            '  mask = [.false., .false., .false.]'//new_line('a')// &
            '  stop any(mask)'//new_line('a')// &
            'end program main'
        test_any_all_false_returns_zero = expect_exit_status( &
            source, 0, scratch_path('ffc_session_any_false_test'))
    end function test_any_all_false_returns_zero

    logical function test_all_all_true()
        ! all(mask) returns true when every element is true.
        character(len=*), parameter :: source = &
            'program main'//new_line('a')// &
            '  logical :: mask(3)'//new_line('a')// &
            '  mask = [.true., .true., .true.]'//new_line('a')// &
            '  stop all(mask)'//new_line('a')// &
            'end program main'
        test_all_all_true = expect_exit_status( &
            source, 1, scratch_path('ffc_session_all_true_test'))
    end function test_all_all_true

    logical function test_all_mixed_returns_zero()
        ! all(mask) returns false when any element is false.
        character(len=*), parameter :: source = &
            'program main'//new_line('a')// &
            '  logical :: mask(3)'//new_line('a')// &
            '  mask = [.true., .false., .true.]'//new_line('a')// &
            '  stop all(mask)'//new_line('a')// &
            'end program main'
        test_all_mixed_returns_zero = expect_exit_status( &
            source, 0, scratch_path('ffc_session_all_mixed_test'))
    end function test_all_mixed_returns_zero

    logical function test_maxloc_integer_dim()
        ! maxloc(a, dim=1) on a rank-1 integer array returns the 1-based index
        ! of the largest element (a(4)=9 here).
        character(len=*), parameter :: source = &
            'program main'//new_line('a')// &
            '  integer :: a(5)'//new_line('a')// &
            '  a = [3, 7, 2, 9, 4]'//new_line('a')// &
            '  stop maxloc(a, dim=1)'//new_line('a')// &
            'end program main'
        test_maxloc_integer_dim = expect_exit_status( &
            source, 4, scratch_path('ffc_session_maxloc_int_test'))
    end function test_maxloc_integer_dim

    logical function test_minloc_integer_dim()
        ! minloc(a, 1) returns the index of the smallest element (a(3)=2).
        character(len=*), parameter :: source = &
            'program main'//new_line('a')// &
            '  integer :: a(5)'//new_line('a')// &
            '  a = [3, 7, 2, 9, 4]'//new_line('a')// &
            '  stop minloc(a, 1)'//new_line('a')// &
            'end program main'
        test_minloc_integer_dim = expect_exit_status( &
            source, 3, scratch_path('ffc_session_minloc_int_test'))
    end function test_minloc_integer_dim

    logical function test_maxloc_real_first_tie()
        ! On a tie, maxloc returns the first occurrence (both a(2),a(4)=9.0).
        character(len=*), parameter :: source = &
            'program main'//new_line('a')// &
            '  real :: a(5)'//new_line('a')// &
            '  a = [3.0, 9.0, 2.0, 9.0, 4.0]'//new_line('a')// &
            '  stop maxloc(a, dim=1)'//new_line('a')// &
            'end program main'
        test_maxloc_real_first_tie = expect_exit_status( &
            source, 2, scratch_path('ffc_session_maxloc_tie_test'))
    end function test_maxloc_real_first_tie

    logical function test_minloc_with_mask()
        ! minloc with a logical mask considers only masked elements; the
        ! smallest masked value is a(5)=4 among indices 1,3,5 (3,2,4).
        character(len=*), parameter :: source = &
            'program main'//new_line('a')// &
            '  real :: a(5)'//new_line('a')// &
            '  logical :: m(5)'//new_line('a')// &
            '  a = [3.0, 7.0, 2.0, 9.0, 4.0]'//new_line('a')// &
            '  m = [.true., .false., .false., .false., .true.]'//new_line('a')// &
            '  stop minloc(a, dim=1, mask=m)'//new_line('a')// &
            'end program main'
        ! Among masked indices 1 (3.0) and 5 (4.0), the minimum is index 1.
        test_minloc_with_mask = expect_exit_status( &
            source, 1, scratch_path('ffc_session_minloc_mask_test'))
    end function test_minloc_with_mask

    logical function test_whole_bounds_and_shape_arrays()
        ! LBOUND and UBOUND without DIM keep declared and allocated lower
        ! bounds, and a section has lower bounds 1.
        character(len=*), parameter :: source = &
            'program main'//new_line('a')// &
            '  integer :: m(0:2,-1:3), b(2), c(1)'//new_line('a')// &
            '  integer, allocatable :: x(:)'//new_line('a')// &
            '  b = lbound(m)'//new_line('a')// &
            '  print *, b'//new_line('a')// &
            '  b = ubound(m)'//new_line('a')// &
            '  print *, b'//new_line('a')// &
            '  b = shape(m(1:2, 0:3:2))'//new_line('a')// &
            '  print *, b, lbound(m(1:2, 0:3:2))'//new_line('a')// &
            '  allocate(x(2:4))'//new_line('a')// &
            '  c = lbound(x)'//new_line('a')// &
            '  print *, c'//new_line('a')// &
            '  c = ubound(x)'//new_line('a')// &
            '  print *, c'//new_line('a')// &
            'end program main'
        test_whole_bounds_and_shape_arrays = expect_output(source, &
            '           0          -1'//new_line('a')// &
            '           2           3'//new_line('a')// &
            '           2           2           1           1'//new_line('a')// &
            '           2'//new_line('a')// &
            '           4'//new_line('a'), &
            scratch_path('ffc_session_whole_bounds_test'))
    end function test_whole_bounds_and_shape_arrays

    logical function test_print_array_valued_intrinsics()
        ! Array-valued transformational intrinsics as print items print
        ! every result element.
        character(len=*), parameter :: source = &
            'program main'//new_line('a')// &
            '  integer :: m(0:2,-1:3), i'//new_line('a')// &
            '  real :: a(2,3)'//new_line('a')// &
            '  integer :: v(5) = [1,2,3,4,5]'//new_line('a')// &
            '  print *, lbound(m), ubound(m), shape(m)'//new_line('a')// &
            '  a = reshape([(real(i), i=1,6)], [2,3])'//new_line('a')// &
            '  print *, transpose(a)'//new_line('a')// &
            '  print *, cshift(v, 2), eoshift(v, -1)'//new_line('a')// &
            'end program main'
        test_print_array_valued_intrinsics = expect_output(source, &
            '           0          -1           2           3           3'// &
            '           5'//new_line('a')// &
            '   1.00000000       3.00000000       5.00000000       2.00000000'// &
            '       4.00000000       6.00000000    '//new_line('a')// &
            '           3           4           5           1           2'// &
            '           0           1           2           3           4'// &
            new_line('a'), scratch_path('ffc_session_print_array_intrinsics_test'))
    end function test_print_array_valued_intrinsics

    logical function test_large_array_reductions()
        ! SUM, PRODUCT, MAXVAL and MINVAL of a named constant-shape array are
        ! one loop, so 50000 elements compile like 5.
        character(len=*), parameter :: source = &
            'program main'//new_line('a')// &
            '  real :: a(50000)'//new_line('a')// &
            '  integer :: k(50000), i'//new_line('a')// &
            '  do i = 1, 50000'//new_line('a')// &
            '    a(i) = mod(i, 7) * 0.5'//new_line('a')// &
            '    k(i) = mod(i*13, 101) - 50'//new_line('a')// &
            '  end do'//new_line('a')// &
            '  print *, sum(a), maxval(a), minval(a)'//new_line('a')// &
            '  print *, sum(k), maxval(k), minval(k), product(k(1:3))'//new_line('a')// &
            'end program main'
        test_large_array_reductions = expect_output(source, &
            '   75001.5000       3.00000000       0.00000000    '//new_line('a')// &
            '         -55          50         -50       -9768'//new_line('a'), &
            scratch_path('ffc_session_large_array_reductions_test'))
    end function test_large_array_reductions

    logical function test_print_masked_reductions()
        ! A logical MASK argument does not make the reduction a logical
        ! print item (#766).
        character(len=*), parameter :: source = &
            'program main'//new_line('a')// &
            '  integer :: a(5)'//new_line('a')// &
            '  a = [1, 2, 3, 4, 5]'//new_line('a')// &
            '  print *, sum(a, mask=a > 2), maxval(a, mask=a < 4), '// &
            'minval(a, a > 2)'//new_line('a')// &
            '  print *, count(a > 2), count(mask=a > 2), btest(a(3), 1)'// &
            new_line('a')// &
            'end program main'
        test_print_masked_reductions = expect_output_matches_gfortran(source, &
            'print_masked_reductions')
    end function test_print_masked_reductions

    logical function test_print_matmul()
        ! Matrix-matrix, matrix-vector and vector-matrix products as print
        ! items, for integer, real(4) and real(8).
        character(len=*), parameter :: source = &
            'program main'//new_line('a')// &
            '  real :: a(2,3), b(3,2), v(3)'//new_line('a')// &
            '  integer :: ia(2,2), ib(2,2), iv(2)'//new_line('a')// &
            '  real(8) :: d(2,2), e(2)'//new_line('a')// &
            '  a = reshape([1., 2., 3., 4., 5., 6.], [2, 3])'//new_line('a')// &
            '  b = reshape([1., 0., 2., 1., 0., 3.], [3, 2])'//new_line('a')// &
            '  v = [1., -1., 2.]'//new_line('a')// &
            '  ia = reshape([1, 2, 3, 4], [2, 2])'//new_line('a')// &
            '  ib = reshape([0, 1, 1, 0], [2, 2])'//new_line('a')// &
            '  iv = [5, 7]'//new_line('a')// &
            '  d = reshape([0.5d0, 1d0, 2d0, 0.25d0], [2, 2])'//new_line('a')// &
            '  e = [3d0, 1d0]'//new_line('a')// &
            '  print *, matmul(a, b)'//new_line('a')// &
            '  print *, matmul(a, v), matmul(v, b)'//new_line('a')// &
            '  print *, matmul(ia, ib), matmul(iv, ia)'//new_line('a')// &
            '  print *, matmul(d, e), matmul(e, d), matmul(d, d)'//new_line('a')// &
            'end program main'
        test_print_matmul = expect_output_matches_gfortran(source, 'print_matmul')
    end function test_print_matmul

end subroutine case_test_session_array_intrinsics_compiler
