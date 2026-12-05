! fo: dispatcher
module ffc_case_test_session_unsupported_expression_node_compiler
    implicit none
    private
    public :: case_test_session_unsupported_expression_node_compiler
    interface
        subroutine case_test_session_unsupported_expression_node_compiler()
        end subroutine case_test_session_unsupported_expression_node_compiler
    end interface
end module ffc_case_test_session_unsupported_expression_node_compiler

subroutine case_test_session_unsupported_expression_node_compiler()
    use ffc_test_support, only: expect_error_contains, scratch_path
    implicit none
    save

    ! An expression node a scalar lowering cannot handle is named in the
    ! diagnostic, so the unsupported construct can be found in the source.
    character(len=*), parameter :: source = &
        'program main'//new_line('a')// &
        '    implicit none'//new_line('a')// &
        '    real, allocatable :: a(:, :)'//new_line('a')// &
        '    allocate(a(2:5, 5:10))'//new_line('a')// &
        '    print *, size(a)'//new_line('a')// &
        'end program main'

    if (.not. expect_error_contains(source, &
            'cannot lower a range_expression node as a integer value', &
            scratch_path('ffc_unsupported_expression_node'))) stop 1
    print *, 'PASS: unsupported expression nodes are named in diagnostics'
end subroutine case_test_session_unsupported_expression_node_compiler
