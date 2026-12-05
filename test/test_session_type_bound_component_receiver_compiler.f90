! fo: dispatcher
module ffc_case_test_session_type_bound_component_receiver_compiler
    implicit none
    private
    public :: case_test_session_type_bound_component_receiver_compiler
    interface
        subroutine case_test_session_type_bound_component_receiver_compiler()
        end subroutine case_test_session_type_bound_component_receiver_compiler
    end interface
end module ffc_case_test_session_type_bound_component_receiver_compiler

subroutine case_test_session_type_bound_component_receiver_compiler()
    ! A type-bound subroutine or function called on a derived component,
    ! h%inner%show() or o%m%inner%get(): the class(t) passed-object dummy
    ! receives a descriptor of the component. The bare component address
    ! made the callee read garbage and crash.
    use ffc_test_support, only: expect_output_matches_gfortran
    implicit none
    save

    character(len=*), parameter :: nl = new_line('a')
    character(len=*), parameter :: source = &
        'module tb6_m'//nl// &
        '  implicit none'//nl// &
        '  type :: leaf'//nl// &
        '    integer :: v = 0'//nl// &
        '  contains'//nl// &
        '    procedure :: show'//nl// &
        '    procedure :: get'//nl// &
        '  end type leaf'//nl// &
        '  type :: mid'//nl// &
        '    real :: pad(3) = 0'//nl// &
        '    type(leaf) :: inner'//nl// &
        '  end type mid'//nl// &
        '  type :: outer'//nl// &
        '    integer :: tag = 1'//nl// &
        '    type(mid) :: m'//nl// &
        '  end type outer'//nl// &
        'contains'//nl// &
        '  subroutine show(self)'//nl// &
        '    class(leaf), intent(in) :: self'//nl// &
        '    print *, self%v'//nl// &
        '  end subroutine show'//nl// &
        '  integer function get(self)'//nl// &
        '    class(leaf), intent(in) :: self'//nl// &
        '    get = self%v * 2'//nl// &
        '  end function get'//nl// &
        'end module tb6_m'//nl// &
        'program tb6'//nl// &
        '  use tb6_m'//nl// &
        '  implicit none'//nl// &
        '  type(mid) :: h'//nl// &
        '  type(outer) :: o'//nl// &
        '  h%inner%v = 42'//nl// &
        '  o%m%inner%v = 5'//nl// &
        '  call h%inner%show()'//nl// &
        '  call o%m%inner%show()'//nl// &
        '  print *, h%inner%get(), o%m%inner%get()'//nl// &
        'end program tb6'

    if (.not. expect_output_matches_gfortran(source, &
            'type_bound_component_receiver')) error stop 1
    print *, 'PASS: type-bound calls on derived components'
end subroutine case_test_session_type_bound_component_receiver_compiler
