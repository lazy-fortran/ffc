! fo: dispatcher
module ffc_case_test_session_runtime_allocation_state_compiler
    implicit none
    private
    public :: case_test_session_runtime_allocation_state_compiler
    interface
        subroutine case_test_session_runtime_allocation_state_compiler()
        end subroutine case_test_session_runtime_allocation_state_compiler
    end interface
end module ffc_case_test_session_runtime_allocation_state_compiler

subroutine case_test_session_runtime_allocation_state_compiler()
    use ffc_test_support, only: expect_output_matches_gfortran, &
        expect_error_contains, scratch_path
    implicit none
    save

    logical :: passed

    passed = .true.
    if (.not. test_allocate_in_branches()) passed = .false.
    if (.not. test_move_alloc_growth()) passed = .false.
    if (.not. test_scalar_pointer_branches()) passed = .false.
    if (.not. test_pointer_loop_refused()) passed = .false.
    if (.not. passed) stop 1
    print *, 'PASS: allocation and association state across branches and loops'

contains

    logical function test_allocate_in_branches()
        character(len=*), parameter :: source = &
            'program allocate_in_branches'//new_line('a')// &
            '    implicit none'//new_line('a')// &
            '    integer, allocatable :: a(:)'//new_line('a')// &
            '    integer :: i'//new_line('a')// &
            '    do i = 1, 3'//new_line('a')// &
            '        if (i == 2) then'//new_line('a')// &
            '            allocate(a(5))'//new_line('a')// &
            '        else'//new_line('a')// &
            '            allocate(a(2))'//new_line('a')// &
            '        end if'//new_line('a')// &
            '        a = i'//new_line('a')// &
            '        print *, size(a), sum(a)'//new_line('a')// &
            '        deallocate(a)'//new_line('a')// &
            '    end do'//new_line('a')// &
            'end program allocate_in_branches'

        test_allocate_in_branches = expect_output_matches_gfortran(source, &
            'runtime_allocation_state_01')
    end function test_allocate_in_branches

    logical function test_move_alloc_growth()
        character(len=*), parameter :: source = &
            'program move_alloc_growth'//new_line('a')// &
            '    implicit none'//new_line('a')// &
            '    integer, allocatable :: a(:), tmp(:)'//new_line('a')// &
            '    integer :: i'//new_line('a')// &
            '    allocate(a(1))'//new_line('a')// &
            '    a = 0'//new_line('a')// &
            '    do i = 2, 4'//new_line('a')// &
            '        print *, size(a)'//new_line('a')// &
            '        allocate(tmp(i))'//new_line('a')// &
            '        tmp = i'//new_line('a')// &
            '        call move_alloc(tmp, a)'//new_line('a')// &
            '        print *, size(a), sum(a)'//new_line('a')// &
            '    end do'//new_line('a')// &
            '    print *, size(a)'//new_line('a')// &
            'end program move_alloc_growth'

        test_move_alloc_growth = expect_output_matches_gfortran(source, &
            'runtime_allocation_state_02')
    end function test_move_alloc_growth

    logical function test_scalar_pointer_branches()
        character(len=*), parameter :: source = &
            'program scalar_pointer_branches'//new_line('a')// &
            '    implicit none'//new_line('a')// &
            '    integer, pointer :: p, q'//new_line('a')// &
            '    integer, target :: t1 = 2, t2 = 1'//new_line('a')// &
            '    integer :: n'//new_line('a')// &
            '    n = command_argument_count()'//new_line('a')// &
            '    if (n > 0) then'//new_line('a')// &
            '        p => t1'//new_line('a')// &
            '    else'//new_line('a')// &
            '        p => t2'//new_line('a')// &
            '    end if'//new_line('a')// &
            '    if (n == 0) then'//new_line('a')// &
            '        q => t1'//new_line('a')// &
            '    else'//new_line('a')// &
            '        q => t2'//new_line('a')// &
            '    end if'//new_line('a')// &
            '    print *, p, q'//new_line('a')// &
            '    p = 5'//new_line('a')// &
            '    q = 7'//new_line('a')// &
            '    print *, t1, t2'//new_line('a')// &
            'end program scalar_pointer_branches'

        test_scalar_pointer_branches = expect_output_matches_gfortran(source, &
            'runtime_allocation_state_03')
    end function test_scalar_pointer_branches

    logical function test_pointer_loop_refused()
        ! Until pointers carry run-time association (#950), a pointer whose
        ! association changes inside a loop is refused, not miscompiled.
        character(len=*), parameter :: source = &
            'program pointer_loop'//new_line('a')// &
            '    implicit none'//new_line('a')// &
            '    integer, target :: a(3) = [1, 2, 3], b(3) = [7, 8, 9]'// &
            new_line('a')// &
            '    integer, pointer :: p(:)'//new_line('a')// &
            '    integer :: i'//new_line('a')// &
            '    do i = 1, 2'//new_line('a')// &
            '        if (i == 2) p => a'//new_line('a')// &
            '        if (i == 1) p => b'//new_line('a')// &
            '        print *, p(1)'//new_line('a')// &
            '    end do'//new_line('a')// &
            'end program pointer_loop'

        test_pointer_loop_refused = expect_error_contains(source, &
            'pointer association', scratch_path('ffc_runtime_state_pointer_loop'))
    end function test_pointer_loop_refused

end subroutine case_test_session_runtime_allocation_state_compiler
