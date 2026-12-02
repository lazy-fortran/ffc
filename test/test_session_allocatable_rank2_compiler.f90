! fo: dispatcher
module ffc_case_test_session_allocatable_rank2_compiler
    implicit none
    private
    public :: case_test_session_allocatable_rank2_compiler
    interface
        subroutine case_test_session_allocatable_rank2_compiler()
        end subroutine case_test_session_allocatable_rank2_compiler
    end interface
end module ffc_case_test_session_allocatable_rank2_compiler

subroutine case_test_session_allocatable_rank2_compiler()
    ! Rank-2 integer allocatable: allocate(a(m,n)), a(i,j) element access
    ! (#244 slice B2e). Fill in loops, read back, sum, and check via stop code.
    use ffc_test_support, only: scratch_path, expect_exit_status, expect_output
    implicit none
    save

    logical :: all_passed

    print *, '=== direct session allocatable rank-2 compiler test ==='

    all_passed = .true.
    if (.not. test_element_write_read()) all_passed = .false.
    if (.not. test_fill_and_sum()) all_passed = .false.
    if (.not. test_whole_array_print()) all_passed = .false.

    if (.not. all_passed) stop 1
    print *, 'PASS: rank-2 integer allocatable lowers through LIRIC'

contains

    logical function test_element_write_read()
        ! a(2,3) = 17; stop a(2,3)
        character(len=*), parameter :: source = &
            'program main'//new_line('a')// &
            '  integer, allocatable :: a(:,:)'//new_line('a')// &
            '  allocate(a(3,4))'//new_line('a')// &
            '  a(2,3) = 17'//new_line('a')// &
            '  stop a(2,3)'//new_line('a')// &
            'end program main'

        test_element_write_read = expect_exit_status( &
            source, 17, scratch_path('ffc_alloc2d_single'))
    end function test_element_write_read

    logical function test_fill_and_sum()
        ! Fill a(i,j) = i*3 + j for 2x3 matrix, sum = sum over all elements.
        ! a(1,1)=4 a(1,2)=5 a(1,3)=6  a(2,1)=7 a(2,2)=8 a(2,3)=9 -> sum=39
        character(len=*), parameter :: source = &
            'program main'//new_line('a')// &
            '  integer, allocatable :: a(:,:)'//new_line('a')// &
            '  integer :: i, j, total'//new_line('a')// &
            '  allocate(a(2,3))'//new_line('a')// &
            '  do j = 1, 3'//new_line('a')// &
            '    do i = 1, 2'//new_line('a')// &
            '      a(i,j) = i * 3 + j'//new_line('a')// &
            '    end do'//new_line('a')// &
            '  end do'//new_line('a')// &
            '  total = 0'//new_line('a')// &
            '  do j = 1, 3'//new_line('a')// &
            '    do i = 1, 2'//new_line('a')// &
            '      total = total + a(i,j)'//new_line('a')// &
            '    end do'//new_line('a')// &
            '  end do'//new_line('a')// &
            '  stop total'//new_line('a')// &
            'end program main'

        test_fill_and_sum = expect_exit_status( &
            source, 39, scratch_path('ffc_alloc2d_sum'))
    end function test_fill_and_sum

    logical function test_whole_array_print()
        ! A whole rank-2 or rank-3 allocatable prints every element in array
        ! element order, also when the extent is known only at run time.
        character(len=*), parameter :: source = &
            'program main'//new_line('a')// &
            '  real, allocatable :: x(:,:)'//new_line('a')// &
            '  integer, allocatable :: m(:,:), c(:,:,:)'//new_line('a')// &
            '  integer :: n, i, j'//new_line('a')// &
            '  allocate(x(2,2), m(3,2))'//new_line('a')// &
            '  x = 1.5'//new_line('a')// &
            '  do j = 1, 2'//new_line('a')// &
            '    do i = 1, 3'//new_line('a')// &
            '      m(i,j) = 10*i + j'//new_line('a')// &
            '    end do'//new_line('a')// &
            '  end do'//new_line('a')// &
            '  print *, x'//new_line('a')// &
            "  print *, 'm', m, 'end'"//new_line('a')// &
            '  n = 2'//new_line('a')// &
            '  allocate(c(n,1,2))'//new_line('a')// &
            '  c = 7'//new_line('a')// &
            '  c(2,1,2) = 9'//new_line('a')// &
            '  print *, c'//new_line('a')// &
            'end program main'

        test_whole_array_print = expect_output(source, &
            '   1.50000000       1.50000000       1.50000000       1.50000000    '// &
            new_line('a')// &
            ' m          11          21          31          12          22'// &
            '          32 end'//new_line('a')// &
            '           7           7           7           9'//new_line('a'), &
            scratch_path('ffc_alloc_rank2_print_test'))
    end function test_whole_array_print

end subroutine case_test_session_allocatable_rank2_compiler
