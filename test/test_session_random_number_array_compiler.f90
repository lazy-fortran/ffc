! fo: dispatcher
module ffc_case_test_session_random_number_array_compiler
    implicit none
    private
    public :: case_test_session_random_number_array_compiler
    interface
        subroutine case_test_session_random_number_array_compiler()
        end subroutine case_test_session_random_number_array_compiler
    end interface
end module ffc_case_test_session_random_number_array_compiler

subroutine case_test_session_random_number_array_compiler()
    ! RANDOM_NUMBER fills every element of an array harvest with a value in
    ! [0, 1) (F2023 16.9.170), for default real and real(8); GNU SLEEP(0)
    ! returns at once.
    use ffc_test_support, only: expect_output, scratch_path
    implicit none
    save

    character(len=*), parameter :: nl = new_line('a')
    character(len=*), parameter :: source = &
        'program random_array'//nl// &
        '  implicit none'//nl// &
        '  real :: a(3, 50)'//nl// &
        '  double precision :: d(200)'//nl// &
        '  a = -1.0'//nl// &
        '  d = -1.0d0'//nl// &
        '  call random_number(a)'//nl// &
        '  call random_number(d)'//nl// &
        '  call sleep(0)'//nl// &
        '  print *, all(a >= 0.0 .and. a < 1.0), all(d >= 0.0d0 .and. d < 1.0d0)'//nl// &
        '  print *, minval(a) /= maxval(a), minval(d) /= maxval(d)'//nl// &
        'end program random_array'

    if (.not. expect_output(source, ' T T'//nl//' T T'//nl, &
                            scratch_path('ffc_random_number_array'))) error stop 1
    print *, 'PASS: RANDOM_NUMBER fills whole real arrays'
end subroutine case_test_session_random_number_array_compiler
