! fo: dispatcher
module ffc_case_test_session_pointer_array_compiler
    implicit none
    private
    public :: case_test_session_pointer_array_compiler
    interface
        subroutine case_test_session_pointer_array_compiler()
        end subroutine case_test_session_pointer_array_compiler
    end interface
end module ffc_case_test_session_pointer_array_compiler

subroutine case_test_session_pointer_array_compiler()
    use ffc_test_support, only: scratch_path, expect_exit_status, expect_output
    implicit none
    save

    print *, '=== direct session rank-1 pointer/target array compiler test ==='

    ! p => t aliases the target array's storage: a write through p(i) mutates
    ! t(i), and size(p) reports the target extent. stop returns t(2), set to 99
    ! through the pointer.
    if (.not. expect_exit_status( &
        'program main'//new_line('a')// &
        'integer, target :: t(3)'//new_line('a')// &
        'integer, pointer :: p(:)'//new_line('a')// &
        't = [10, 20, 30]'//new_line('a')// &
        'p => t'//new_line('a')// &
        'if (size(p) /= 3) stop 1'//new_line('a')// &
        'p(2) = 99'//new_line('a')// &
        'if (t(2) /= 99) stop 2'//new_line('a')// &
        'stop t(2)'//new_line('a')// &
        'end program main', 99, &
        scratch_path('ffc_session_pointer_array_alias'))) stop 1

    ! A read through the pointer observes a later write to the target element.
    if (.not. expect_exit_status( &
        'program main'//new_line('a')// &
        'integer, target :: t(4)'//new_line('a')// &
        'integer, pointer :: p(:)'//new_line('a')// &
        'p => t'//new_line('a')// &
        't(3) = 7'//new_line('a')// &
        'stop p(3)'//new_line('a')// &
        'end program main', 7, &
        scratch_path('ffc_session_pointer_array_read'))) stop 2

    ! A real target array: pointer element arithmetic flows back to the target.
    if (.not. expect_exit_status( &
        'program main'//new_line('a')// &
        'real, target :: r(3)'//new_line('a')// &
        'real, pointer :: q(:)'//new_line('a')// &
        'r = [1.0, 2.0, 3.0]'//new_line('a')// &
        'q => r'//new_line('a')// &
        'q(1) = q(1) + q(3)'//new_line('a')// &
        'if (abs(r(1) - 4.0) > 1.0e-6) stop 3'//new_line('a')// &
        'stop 0'//new_line('a')// &
        'end program main', 0, &
        scratch_path('ffc_session_pointer_array_real'))) stop 3

    ! Whole-array print through the pointer prints the target's elements.
    if (.not. expect_output( &
        'program main'//new_line('a')// &
        'integer, target :: t(3)'//new_line('a')// &
        'integer, pointer :: p(:)'//new_line('a')// &
        't = [4, 5, 6]'//new_line('a')// &
        'p => t'//new_line('a')// &
        'print *, p'//new_line('a')// &
        'end program main', &
        '           4           5           6'//new_line('a'), &
        scratch_path('ffc_session_pointer_array_print'))) stop 4

    ! A pointer may designate a scalar component projected across a derived
    ! array. Its descriptor must retain the complete-instance byte stride, and
    ! a pointer dummy must preserve that stride through a non-unit section.
    if (.not. expect_exit_status( &
        'program main'//new_line('a')// &
        'type t'//new_line('a')// &
        'integer :: i'//new_line('a')// &
        'real :: x'//new_line('a')// &
        'end type t'//new_line('a')// &
        'type(t), target :: t1(0:3)'//new_line('a')// &
        'integer, pointer :: p(:)'//new_line('a')// &
        'real :: source(4) = [10., 20., 30., 40.]'//new_line('a')// &
        't1%i = [1, 2, 3, 4]'//new_line('a')// &
        't1%x = source'//new_line('a')// &
        'p => t1%i'//new_line('a')// &
        'call z(p)'//new_line('a')// &
        'if (any(t1%i /= [999, 2, 999, 4])) stop 1'//new_line('a')// &
        'if (any(t1%x /= source)) stop 2'//new_line('a')// &
        'contains'//new_line('a')// &
        'subroutine z(q)'//new_line('a')// &
        'integer, pointer :: q(:)'//new_line('a')// &
        'q(1:3:2) = 999'//new_line('a')// &
        'end subroutine z'//new_line('a')// &
        'end program main', 0, &
        scratch_path('ffc_session_pointer_array_derived_component'))) stop 5

    print *, 'PASS: rank-1 integer/real pointer/target array, => , element access'
end subroutine case_test_session_pointer_array_compiler
