! fo: dispatcher
module ffc_case_test_session_allocatable_elementwise_compiler
    implicit none
    private
    public :: case_test_session_allocatable_elementwise_compiler
    interface
        subroutine case_test_session_allocatable_elementwise_compiler()
        end subroutine case_test_session_allocatable_elementwise_compiler
    end interface
end module ffc_case_test_session_allocatable_elementwise_compiler

subroutine case_test_session_allocatable_elementwise_compiler()
    use ffc_test_support, only: scratch_path, expect_output
    implicit none
    save

    print *, '=== direct session allocatable elementwise assignment compiler test ==='
    if (.not. test_allocatable_sum_expression()) stop 1
    if (.not. test_allocatable_self_referencing_expression()) stop 1
    if (.not. test_runtime_extent_expression()) stop 1
    if (.not. test_runtime_extent_rank2_expression()) stop 1
    if (.not. test_automatic_array_expression()) stop 1
    print *, 'PASS: allocatable whole-array assignment from an expression '// &
        'lowers through direct LIRIC'

contains

    logical function test_allocatable_sum_expression()
        ! a = b + c: a, b, c are rank-1 allocatables, all already allocated to
        ! the same constant extent.
        character(len=*), parameter :: source = &
            'program main'//new_line('a')// &
            '  integer, allocatable :: a(:), b(:), c(:)'//new_line('a')// &
            '  allocate(a(3))'//new_line('a')// &
            '  allocate(b(3))'//new_line('a')// &
            '  allocate(c(3))'//new_line('a')// &
            '  b = [1, 2, 3]'//new_line('a')// &
            '  c = [4, 5, 6]'//new_line('a')// &
            '  a = b + c'//new_line('a')// &
            '  print *, a(1), a(2), a(3)'//new_line('a')// &
            'end program main'

        test_allocatable_sum_expression = expect_output( &
            source, '           5           7           9'//new_line('a'), &
            scratch_path('ffc_alloc_ew_sum_test'))
    end function test_allocatable_sum_expression

    logical function test_allocatable_self_referencing_expression()
        ! a = a * 3: the target allocatable also appears as a source operand.
        character(len=*), parameter :: source = &
            'program main'//new_line('a')// &
            '  integer, allocatable :: a(:)'//new_line('a')// &
            '  allocate(a(3))'//new_line('a')// &
            '  a = [1, 2, 3]'//new_line('a')// &
            '  a = a * 3'//new_line('a')// &
            '  print *, a(1), a(2), a(3)'//new_line('a')// &
            'end program main'

        test_allocatable_self_referencing_expression = expect_output( &
            source, '           3           6           9'//new_line('a'), &
            scratch_path('ffc_alloc_ew_self_test'))
    end function test_allocatable_self_referencing_expression

    logical function test_runtime_extent_expression()
        ! The extent comes from a loop, so only the descriptor knows it. r is
        ! unallocated and takes the shape of the integer expression.
        character(len=*), parameter :: source = &
            'program main'//new_line('a')// &
            '  integer, allocatable :: a(:)'//new_line('a')// &
            '  real, allocatable :: r(:)'//new_line('a')// &
            '  integer :: n, i'//new_line('a')// &
            '  n = 1'//new_line('a')// &
            '  do i = 1, 3'//new_line('a')// &
            '    n = n + 1'//new_line('a')// &
            '  end do'//new_line('a')// &
            '  allocate(a(n))'//new_line('a')// &
            '  do i = 1, n'//new_line('a')// &
            '    a(i) = i'//new_line('a')// &
            '  end do'//new_line('a')// &
            '  a = a * 3 - 1'//new_line('a')// &
            '  r = a / 2.0 + 1'//new_line('a')// &
            '  print *, size(r), a'//new_line('a')// &
            '  print *, r'//new_line('a')// &
            'end program main'

        test_runtime_extent_expression = expect_output(source, &
            '           4           2           5           8          11'// &
            new_line('a')// &
            '   2.00000000       3.50000000       5.00000000       6.50000000    '// &
            new_line('a'), scratch_path('ffc_alloc_ew_runtime_test'))
    end function test_runtime_extent_expression

    logical function test_runtime_extent_rank2_expression()
        ! Rank-2 runtime extents: the broadcast and the expressions cover all
        ! n*3 elements, not only the first column.
        character(len=*), parameter :: source = &
            'program main'//new_line('a')// &
            '  real, allocatable :: x(:,:), y(:,:)'//new_line('a')// &
            '  integer :: n'//new_line('a')// &
            '  n = 1'//new_line('a')// &
            '  n = n + 1'//new_line('a')// &
            '  allocate(x(n,3))'//new_line('a')// &
            '  x = 1.5'//new_line('a')// &
            '  y = 2.0 * x - 1.0'//new_line('a')// &
            '  x = x + y'//new_line('a')// &
            '  print *, size(y, 1), size(y, 2), x(2,3), y(1,2)'//new_line('a')// &
            'end program main'

        test_runtime_extent_rank2_expression = expect_output(source, &
            '           2           3   3.50000000       2.00000000    '// &
            new_line('a'), scratch_path('ffc_alloc_ew_runtime_rank2_test'))
    end function test_runtime_extent_rank2_expression

    logical function test_automatic_array_expression()
        ! Explicit-shape dummy and automatic arrays sized by a dummy argument.
        character(len=*), parameter :: source = &
            'program main'//new_line('a')// &
            '  real :: a(4) = [1.0, 4.0, 9.0, 16.0]'//new_line('a')// &
            '  call s(a, 4)'//new_line('a')// &
            'contains'//new_line('a')// &
            '  subroutine s(x, n)'//new_line('a')// &
            '    integer :: n'//new_line('a')// &
            '    real :: x(n), y(n)'//new_line('a')// &
            '    logical :: m(n)'//new_line('a')// &
            '    y = sqrt(x) + 2.0 * x'//new_line('a')// &
            '    m = y > 10.0'//new_line('a')// &
            '    print *, y'//new_line('a')// &
            '    print *, m'//new_line('a')// &
            '  end subroutine s'//new_line('a')// &
            'end program main'

        test_automatic_array_expression = expect_output(source, &
            '   3.00000000       10.0000000       21.0000000       36.0000000    '// &
            new_line('a')//' F F T T'//new_line('a'), &
            scratch_path('ffc_alloc_ew_automatic_test'))
    end function test_automatic_array_expression

end subroutine case_test_session_allocatable_elementwise_compiler
