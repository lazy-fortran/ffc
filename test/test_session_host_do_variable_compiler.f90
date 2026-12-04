! fo: dispatcher
module ffc_case_test_session_host_do_variable_compiler
    implicit none
    private
    public :: case_test_session_host_do_variable_compiler
    interface
        subroutine case_test_session_host_do_variable_compiler()
        end subroutine case_test_session_host_do_variable_compiler
    end interface
end module ffc_case_test_session_host_do_variable_compiler

subroutine case_test_session_host_do_variable_compiler()
    ! An internal procedure may use its host's variable as a DO variable
    ! (F2023 19.5.1.4); the loop then updates the host's storage.
    use ffc_test_support, only: expect_output_matches_gfortran
    implicit none
    save

    character(len=*), parameter :: nl = new_line('a')
    character(len=*), parameter :: source = &
        'program host_do'//nl// &
        '  implicit none'//nl// &
        '  integer :: i, total'//nl// &
        '  total = 0'//nl// &
        '  call accumulate()'//nl// &
        '  print *, total, i'//nl// &
        'contains'//nl// &
        '  subroutine accumulate()'//nl// &
        '    do i = 1, 4'//nl// &
        '      total = total + 10'//nl// &
        '    end do'//nl// &
        '  end subroutine accumulate'//nl// &
        'end program host_do'

    if (.not. expect_output_matches_gfortran(source, 'host_do_variable')) &
        error stop 1
    print *, 'PASS: a host variable works as an internal DO variable'
end subroutine case_test_session_host_do_variable_compiler
