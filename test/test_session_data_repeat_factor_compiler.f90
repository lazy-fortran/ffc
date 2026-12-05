! fo: dispatcher
module ffc_case_test_session_data_repeat_factor_compiler
    implicit none
    private
    public :: case_test_session_data_repeat_factor_compiler
    interface
        subroutine case_test_session_data_repeat_factor_compiler()
        end subroutine case_test_session_data_repeat_factor_compiler
    end interface
end module ffc_case_test_session_data_repeat_factor_compiler

subroutine case_test_session_data_repeat_factor_compiler()
    ! DATA repeat factors r*c in BLOCK DATA and in a saved local: each run
    ! shares one folded value, zeros keep the zeroed storage, and -0.0 is
    ! still written. Values of every element kind match gfortran.
    use ffc_test_support, only: expect_output_matches_gfortran
    implicit none
    save

    character(len=*), parameter :: nl = new_line('a')
    character(len=*), parameter :: source = &
        'block data init'//nl// &
        '  integer :: a(8)'//nl// &
        '  real :: x(5)'//nl// &
        '  double precision :: d(4)'//nl// &
        '  logical :: l(3)'//nl// &
        '  common /c/ a, x, d, l'//nl// &
        '  data a /3*7, 2*0, 2*-1, 9/'//nl// &
        '  data x /2*0.0, -0.0, 2*2.5/'//nl// &
        '  data d /4*0.25d0/'//nl// &
        '  data l /2*.true., .false./'//nl// &
        'end block data'//nl// &
        'program data_repeat'//nl// &
        '  integer :: a(8)'//nl// &
        '  real :: x(5)'//nl// &
        '  double precision :: d(4)'//nl// &
        '  logical :: l(3)'//nl// &
        '  common /c/ a, x, d, l'//nl// &
        '  real, save :: s(6)'//nl// &
        '  data s /4*1.5, 2*0.0/'//nl// &
        '  print *, a, x, d, l'//nl// &
        '  print *, s, sign(1.0, x(3))'//nl// &
        'end program data_repeat'

    if (.not. expect_output_matches_gfortran(source, 'data_repeat_factor')) &
        error stop 1
    print *, 'PASS: DATA repeat factors'
end subroutine case_test_session_data_repeat_factor_compiler
