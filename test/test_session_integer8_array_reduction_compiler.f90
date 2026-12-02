! fo: dispatcher
module ffc_case_test_session_integer8_array_reduction_compiler
    implicit none
    private
    public :: case_test_session_integer8_array_reduction_compiler
    interface
        subroutine case_test_session_integer8_array_reduction_compiler()
        end subroutine case_test_session_integer8_array_reduction_compiler
    end interface
end module ffc_case_test_session_integer8_array_reduction_compiler

subroutine case_test_session_integer8_array_reduction_compiler()
    use ffc_test_support, only: scratch_path, expect_exit_status
    implicit none
    save

    character(len=*), parameter :: source = &
        'program main'//new_line('a')// &
        '  integer(8) :: a(4)'//new_line('a')// &
        '  integer :: b(3)'//new_line('a')// &
        '  a = [1_8, 4_8, 2_8, 3_8]'//new_line('a')// &
        '  b = [5, 2, 7]'//new_line('a')// &
        '  if (maxval(a) /= 4_8) error stop 1'//new_line('a')// &
        '  if (minval(a) /= 1_8) error stop 2'//new_line('a')// &
        '  if (maxval(b) + 1_8 /= 8_8) error stop 3'//new_line('a')// &
        '  if (minval(b) /= 2_8) error stop 4'//new_line('a')// &
        'end program main'

    if (.not. expect_exit_status(source, 0, &
        scratch_path('ffc_session_integer8_reduction_test'))) stop 1
    print *, 'PASS: integer(8) array maxval/minval lower through direct LIRIC'
end subroutine case_test_session_integer8_array_reduction_compiler
