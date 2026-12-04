! fo: dispatcher
module ffc_case_test_cli_infer_flag
    implicit none
    private
    public :: case_test_cli_infer_flag
    interface
        subroutine case_test_cli_infer_flag()
        end subroutine case_test_cli_infer_flag
    end interface
end module ffc_case_test_cli_infer_flag

subroutine case_test_cli_infer_flag()
    ! --infer compiles a .f90 source as Lazy Fortran, as LFortran's --infer
    ! does for its type inference extension.
    use ffc_test_support, only: expect_cli_no_error, scratch_path
    implicit none
    save

    character(len=*), parameter :: nl = new_line('a')

    if (.not. expect_cli_no_error('program walrus'//nl// &
                                  '    x := 42'//nl// &
                                  '    if (x /= 42) error stop'//nl// &
                                  'end program walrus', &
                                  scratch_path('ffc_cli_infer_flag'), &
                                  '--infer')) error stop 1
    print *, 'PASS: --infer compiles Lazy Fortran in a .f90 file'
end subroutine case_test_cli_infer_flag
