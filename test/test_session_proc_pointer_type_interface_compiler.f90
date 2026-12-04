! fo: dispatcher
module ffc_case_test_session_proc_pointer_type_interface_compiler
    implicit none
    private
    public :: case_test_session_proc_pointer_type_interface_compiler
    interface
        subroutine case_test_session_proc_pointer_type_interface_compiler()
        end subroutine case_test_session_proc_pointer_type_interface_compiler
    end interface
end module ffc_case_test_session_proc_pointer_type_interface_compiler

subroutine case_test_session_proc_pointer_type_interface_compiler()
    ! procedure(real), pointer declares a pointer to a real function
    ! (F2023 15.4.3.6); a call through it returns a real.
    use ffc_test_support, only: expect_output_matches_gfortran
    implicit none
    save

    character(len=*), parameter :: nl = new_line('a')
    character(len=*), parameter :: source = &
        'module proc_type_m'//nl// &
        'contains'//nl// &
        '  real function half(n)'//nl// &
        '    integer :: n'//nl// &
        '    half = n / 2.0'//nl// &
        '  end function half'//nl// &
        '  double precision function third(n)'//nl// &
        '    integer :: n'//nl// &
        '    third = n / 3.0d0'//nl// &
        '  end function third'//nl// &
        '  subroutine show(f, g)'//nl// &
        '    procedure(real), pointer :: f'//nl// &
        '    procedure(double precision), pointer :: g'//nl// &
        '    print *, f(5), g(2)'//nl// &
        '  end subroutine show'//nl// &
        'end module proc_type_m'//nl// &
        'program main'//nl// &
        '  use proc_type_m'//nl// &
        '  procedure(real), pointer :: p => null()'//nl// &
        '  procedure(double precision), pointer :: q => null()'//nl// &
        '  p => half'//nl// &
        '  q => third'//nl// &
        '  call show(p, q)'//nl// &
        'end program main'

    if (.not. expect_output_matches_gfortran(source, 'proc_pointer_type_interface')) &
        error stop 1
    print *, 'PASS: procedure(type-spec) pointers return that type'
end subroutine case_test_session_proc_pointer_type_interface_compiler
