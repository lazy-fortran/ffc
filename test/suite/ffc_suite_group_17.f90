module ffc_suite_group_17
    use ffc_case_test_session_whole_array_print_loop_compiler, only: &
        case_test_session_whole_array_print_loop_compiler
    use ffc_case_test_session_write_stdout_compiler, only: &
        case_test_session_write_stdout_compiler
    implicit none
    private
    public :: run_group
contains
    subroutine run_group(name, matched)
        character(len=*), intent(in) :: name
        logical, intent(out) :: matched

        matched = .true.
        select case (name)
        case ("test_session_whole_array_print_loop_compiler")
            call case_test_session_whole_array_print_loop_compiler()
        case ("test_session_write_stdout_compiler")
            call case_test_session_write_stdout_compiler()
        case default
            matched = .false.
        end select
    end subroutine run_group
end module ffc_suite_group_17
