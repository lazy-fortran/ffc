! fo: dispatcher
module ffc_case_test_session_structured_control_compiler
    implicit none
    private
    public :: case_test_session_structured_control_compiler
    interface
        subroutine case_test_session_structured_control_compiler()
        end subroutine case_test_session_structured_control_compiler
    end interface
end module ffc_case_test_session_structured_control_compiler

subroutine case_test_session_structured_control_compiler()
    use ffc_test_support, only: scratch_path, expect_exit_status
    implicit none
    save

    logical :: all_passed

    print *, '=== structured control-flow construct compiler test ==='

    all_passed = .true.
    if (.not. test_block_local_declaration()) all_passed = .false.
    if (.not. test_block_outer_visible()) all_passed = .false.
    if (.not. test_do_concurrent_array_fill()) all_passed = .false.
    if (.not. test_where_stmt_true()) all_passed = .false.
    if (.not. test_where_stmt_false()) all_passed = .false.
    if (.not. test_where_construct_true_branch()) all_passed = .false.
    if (.not. test_where_construct_elsewhere_branch()) all_passed = .false.
    if (.not. test_where_nested_construct()) all_passed = .false.
    if (.not. test_forall_array_fill()) all_passed = .false.

    if (.not. all_passed) stop 1
    print *, 'PASS: BLOCK/DO CONCURRENT/WHERE/FORALL lower through direct LIRIC'

contains

    logical function test_block_local_declaration()
        ! B8b: BLOCK with a local declaration.
        character(len=*), parameter :: source = &
            'program main'//new_line('a')// &
            '  integer :: x'//new_line('a')// &
            '  x = 5'//new_line('a')// &
            '  block'//new_line('a')// &
            '    integer :: y'//new_line('a')// &
            '    y = x + 3'//new_line('a')// &
            '    x = y * 2'//new_line('a')// &
            '  end block'//new_line('a')// &
            '  stop x'//new_line('a')// &
            'end program main'
        test_block_local_declaration = expect_exit_status( &
            source, 16, scratch_path('ffc_block_local_test'))
    end function test_block_local_declaration

    logical function test_block_outer_visible()
        ! BLOCK local symbol does not leak to outer scope.
        character(len=*), parameter :: source = &
            'program main'//new_line('a')// &
            '  integer :: r'//new_line('a')// &
            '  r = 7'//new_line('a')// &
            '  block'//new_line('a')// &
            '    integer :: tmp'//new_line('a')// &
            '    tmp = r + 1'//new_line('a')// &
            '    r = tmp'//new_line('a')// &
            '  end block'//new_line('a')// &
            '  stop r'//new_line('a')// &
            'end program main'
        test_block_outer_visible = expect_exit_status( &
            source, 8, scratch_path('ffc_block_outer_test'))
    end function test_block_outer_visible

    logical function test_do_concurrent_array_fill()
        ! B8d: DO CONCURRENT over a 1-D array.
        character(len=*), parameter :: source = &
            'program main'//new_line('a')// &
            '  integer :: a(4), i, s'//new_line('a')// &
            '  do concurrent (i = 1:4)'//new_line('a')// &
            '    a(i) = i * i'//new_line('a')// &
            '  end do'//new_line('a')// &
            '  s = a(1) + a(2) + a(3) + a(4)'//new_line('a')// &
            '  stop s'//new_line('a')// &
            'end program main'
        ! 1^2 + 2^2 + 3^2 + 4^2 = 1 + 4 + 9 + 16 = 30
        test_do_concurrent_array_fill = expect_exit_status( &
            source, 30, scratch_path('ffc_do_concurrent_test'))
    end function test_do_concurrent_array_fill

    logical function test_where_stmt_true()
        ! B8e: WHERE single-statement, every element selected. WHERE requires a
        ! logical array mask, so the operands are rank-1 arrays.
        character(len=*), parameter :: source = &
            'program main'//new_line('a')// &
            '  integer :: x(3), flag(3)'//new_line('a')// &
            '  x = 5'//new_line('a')// &
            '  flag = 1'//new_line('a')// &
            '  where (flag > 0) x = 99'//new_line('a')// &
            '  stop x(1)'//new_line('a')// &
            'end program main'
        test_where_stmt_true = expect_exit_status( &
            source, 99, scratch_path('ffc_where_stmt_true_test'))
    end function test_where_stmt_true

    logical function test_where_stmt_false()
        ! WHERE single-statement, mask false everywhere: no element changes.
        character(len=*), parameter :: source = &
            'program main'//new_line('a')// &
            '  integer :: x(3), flag(3)'//new_line('a')// &
            '  x = 5'//new_line('a')// &
            '  flag = 0'//new_line('a')// &
            '  where (flag > 0) x = 99'//new_line('a')// &
            '  stop x(1)'//new_line('a')// &
            'end program main'
        test_where_stmt_false = expect_exit_status( &
            source, 5, scratch_path('ffc_where_stmt_false_test'))
    end function test_where_stmt_false

    logical function test_where_construct_true_branch()
        ! WHERE construct: the body runs where the mask holds.
        character(len=*), parameter :: source = &
            'program main'//new_line('a')// &
            '  integer :: x(3), y(3), flag(3)'//new_line('a')// &
            '  x = 5'//new_line('a')// &
            '  y = 0'//new_line('a')// &
            '  flag = 1'//new_line('a')// &
            '  where (flag > 0)'//new_line('a')// &
            '    x = 10'//new_line('a')// &
            '    y = 20'//new_line('a')// &
            '  elsewhere'//new_line('a')// &
            '    x = 99'//new_line('a')// &
            '    y = 99'//new_line('a')// &
            '  end where'//new_line('a')// &
            '  stop x(1) + y(1)'//new_line('a')// &
            'end program main'
        test_where_construct_true_branch = expect_exit_status( &
            source, 30, scratch_path('ffc_where_true_test'))
    end function test_where_construct_true_branch

    logical function test_where_construct_elsewhere_branch()
        ! WHERE construct: ELSEWHERE runs where the mask is false.
        character(len=*), parameter :: source = &
            'program main'//new_line('a')// &
            '  integer :: x(3), flag(3)'//new_line('a')// &
            '  x = 5'//new_line('a')// &
            '  flag = 0'//new_line('a')// &
            '  where (flag > 0)'//new_line('a')// &
            '    x = 99'//new_line('a')// &
            '  elsewhere'//new_line('a')// &
            '    x = 42'//new_line('a')// &
            '  end where'//new_line('a')// &
            '  stop x(1)'//new_line('a')// &
            'end program main'
        test_where_construct_elsewhere_branch = expect_exit_status( &
            source, 42, scratch_path('ffc_where_else_test'))
    end function test_where_construct_elsewhere_branch

    logical function test_where_nested_construct()
        ! Nested WHERE: the inner mask ANDs with the outer mask. Only element 4
        ! satisfies both a > 2 and b == 1, so c(4) becomes 99 and the rest stay 0.
        character(len=*), parameter :: source = &
            'program main'//new_line('a')// &
            '  integer :: a(4), b(4), c(4)'//new_line('a')// &
            '  a = [1, 2, 3, 4]'//new_line('a')// &
            '  b = [0, 1, 0, 1]'//new_line('a')// &
            '  c = 0'//new_line('a')// &
            '  where (a > 2)'//new_line('a')// &
            '    where (b == 1)'//new_line('a')// &
            '      c = 99'//new_line('a')// &
            '    end where'//new_line('a')// &
            '  end where'//new_line('a')// &
            '  stop c(1) + c(2) + c(3) + c(4)'//new_line('a')// &
            'end program main'
        ! Only c(4) = 99; sum = 99.
        test_where_nested_construct = expect_exit_status( &
            source, 99, scratch_path('ffc_where_nested_test'))
    end function test_where_nested_construct

    logical function test_forall_array_fill()
        ! B8f: FORALL masked assignment over a 1-D array.
        character(len=*), parameter :: source = &
            'program main'//new_line('a')// &
            '  integer :: a(4), i, s'//new_line('a')// &
            '  forall (i = 1:4) a(i) = i * 3'//new_line('a')// &
            '  s = a(1) + a(2) + a(3) + a(4)'//new_line('a')// &
            '  stop s'//new_line('a')// &
            'end program main'
        ! 3 + 6 + 9 + 12 = 30
        test_forall_array_fill = expect_exit_status( &
            source, 30, scratch_path('ffc_forall_test'))
    end function test_forall_array_fill

end subroutine case_test_session_structured_control_compiler
