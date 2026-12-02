! fo: dispatcher
module ffc_case_5c140e4c93b8d4c194246fb3
    implicit none
    private
    public :: case_test_session_proc_pointer_component_associated_compiler
    interface
        subroutine case_test_session_proc_pointer_component_associated_compiler()
        end subroutine case_test_session_proc_pointer_component_associated_compiler
    end interface
end module ffc_case_5c140e4c93b8d4c194246fb3

subroutine case_test_session_proc_pointer_component_associated_compiler()
    ! #372: associated(obj%p) and associated(obj%p, target) for procedure
    ! pointer components. A fresh component reads as disassociated, a bound
    ! component reads as associated, and the two-argument form compares the
    ! stored callee address against the named procedure.
    use ffc_test_support, only: scratch_path, expect_exit_status, expect_error_contains, &
        expect_output_matches_gfortran
    implicit none
    save

    print *, '=== procedure pointer component associated compiler test ==='

    ! Null component: associated(obj%p) is false before any => binding.
    if (.not. expect_exit_status( &
        'program main'//new_line('a')// &
        'implicit none'//new_line('a')// &
        'type :: handler_t'//new_line('a')// &
        '  procedure(), pointer :: p => null()'//new_line('a')// &
        'end type handler_t'//new_line('a')// &
        'type(handler_t) :: obj'//new_line('a')// &
        'integer :: code'//new_line('a')// &
        'code = 0'//new_line('a')// &
        'if (.not. associated(obj%p)) code = code + 7'//new_line('a')// &
        'stop code'//new_line('a')// &
        'end program main', 7, &
        scratch_path('ffc_proc_comp_assoc_null_test'))) stop 1

    ! Bound component: one-argument and two-argument forms.
    if (.not. expect_exit_status( &
        'program main'//new_line('a')// &
        'implicit none'//new_line('a')// &
        'type :: handler_t'//new_line('a')// &
        '  procedure(), pointer :: p => null()'//new_line('a')// &
        'end type handler_t'//new_line('a')// &
        'type(handler_t) :: obj'//new_line('a')// &
        'integer :: code'//new_line('a')// &
        'code = 0'//new_line('a')// &
        'obj%p => double_it'//new_line('a')// &
        'if (associated(obj%p)) code = code + 1'//new_line('a')// &
        'if (associated(obj%p, double_it)) code = code + 2'//new_line('a')// &
        'if (.not. associated(obj%p, triple_it)) code = code + 4'//new_line('a')// &
        'stop code'//new_line('a')// &
        'contains'//new_line('a')// &
        'integer function double_it(x)'//new_line('a')// &
        'integer, intent(in) :: x'//new_line('a')// &
        'double_it = x*2'//new_line('a')// &
        'end function double_it'//new_line('a')// &
        'integer function triple_it(x)'//new_line('a')// &
        'integer, intent(in) :: x'//new_line('a')// &
        'triple_it = x*3'//new_line('a')// &
        'end function triple_it'//new_line('a')// &
        'end program main', 7, &
        scratch_path('ffc_proc_comp_assoc_bound_test'))) stop 1

    ! pr66465 shape: a scalar procedure pointer compared against a null
    ! procedure pointer component. Both are disassociated, so the result is
    ! false (F2018 16.9.20: a disassociated POINTER argument never matches).
    if (.not. expect_exit_status( &
        'program main'//new_line('a')// &
        'implicit none'//new_line('a')// &
        'type :: handler_t'//new_line('a')// &
        '  procedure(), pointer :: handler_out => null()'//new_line('a')// &
        'end type handler_t'//new_line('a')// &
        'type(handler_t) :: this'//new_line('a')// &
        'procedure(), pointer :: proc_ptr => null()'//new_line('a')// &
        'integer :: code'//new_line('a')// &
        'code = 0'//new_line('a')// &
        'if (.not. associated(proc_ptr, this%handler_out)) code = 11'// &
        new_line('a')// &
        'stop code'//new_line('a')// &
        'end program main', 11, &
        scratch_path('ffc_proc_comp_assoc_pr66465_test'))) stop 1

    ! Two components bound to the same and to different procedures.
    if (.not. expect_exit_status( &
        'program main'//new_line('a')// &
        'implicit none'//new_line('a')// &
        'type :: handler_t'//new_line('a')// &
        '  procedure(), pointer :: p => null()'//new_line('a')// &
        '  procedure(), pointer :: q => null()'//new_line('a')// &
        'end type handler_t'//new_line('a')// &
        'type(handler_t) :: obj'//new_line('a')// &
        'integer :: code'//new_line('a')// &
        'code = 0'//new_line('a')// &
        'obj%p => double_it'//new_line('a')// &
        'obj%q => double_it'//new_line('a')// &
        'if (associated(obj%p, obj%q)) code = code + 5'//new_line('a')// &
        'obj%q => null()'//new_line('a')// &
        'if (.not. associated(obj%q)) code = code + 6'//new_line('a')// &
        'if (associated(obj%p)) code = code + 8'//new_line('a')// &
        'stop code'//new_line('a')// &
        'contains'//new_line('a')// &
        'integer function double_it(x)'//new_line('a')// &
        'integer, intent(in) :: x'//new_line('a')// &
        'double_it = x*2'//new_line('a')// &
        'end function double_it'//new_line('a')// &
        'end program main', 19, &
        scratch_path('ffc_proc_comp_assoc_pair_test'))) stop 1

    ! Negative: a data object has no procedure interface, so binding it to a
    ! procedure-pointer component is diagnosed rather than silently lowered.
    if (.not. expect_error_contains( &
        'program main'//new_line('a')// &
        'implicit none'//new_line('a')// &
        'type :: handler_t'//new_line('a')// &
        '  procedure(), pointer :: p => null()'//new_line('a')// &
        'end type handler_t'//new_line('a')// &
        'type(handler_t) :: obj'//new_line('a')// &
        'integer :: n'//new_line('a')// &
        'n = 1'//new_line('a')// &
        'obj%p => n'//new_line('a')// &
        'stop 0'//new_line('a')// &
        'end program main', &
        'procedure pointer target is not a procedure', &
        scratch_path('ffc_proc_comp_assoc_bad_target_test'))) stop 1

    ! obj%p(args) and call obj%p(args) through NOPASS procedure-pointer
    ! components with integer, real and real(8) function and subroutine
    ! interfaces.
    if (.not. expect_output_matches_gfortran( &
        'module m4'//new_line('a')// &
        '  implicit none'//new_line('a')// &
        '  abstract interface'//new_line('a')// &
        '    real function area_i(r)'//new_line('a')// &
        '      real, intent(in) :: r'//new_line('a')// &
        '    end function area_i'//new_line('a')// &
        '    integer function count_i(n)'//new_line('a')// &
        '      integer, intent(in) :: n'//new_line('a')// &
        '    end function count_i'//new_line('a')// &
        '    real(8) function scale_i(x, y)'//new_line('a')// &
        '      real(8), intent(in) :: x, y'//new_line('a')// &
        '    end function scale_i'//new_line('a')// &
        '    subroutine act_i(x)'//new_line('a')// &
        '      integer, intent(inout) :: x'//new_line('a')// &
        '    end subroutine act_i'//new_line('a')// &
        '  end interface'//new_line('a')// &
        '  type :: shape'//new_line('a')// &
        '    procedure(area_i), pointer, nopass :: area => null()'//new_line('a')// &
        '    procedure(count_i), pointer, nopass :: sides => null()'//new_line('a')// &
        '    procedure(scale_i), pointer, nopass :: scale => null()'//new_line('a')// &
        '    procedure(act_i), pointer, nopass :: act => null()'//new_line('a')// &
        '  end type shape'//new_line('a')// &
        'contains'//new_line('a')// &
        '  real function circle(r)'//new_line('a')// &
        '    real, intent(in) :: r'//new_line('a')// &
        '    circle = 3.0*r*r'//new_line('a')// &
        '  end function circle'//new_line('a')// &
        '  real function square(r)'//new_line('a')// &
        '    real, intent(in) :: r'//new_line('a')// &
        '    square = r*r'//new_line('a')// &
        '  end function square'//new_line('a')// &
        '  integer function four(n)'//new_line('a')// &
        '    integer, intent(in) :: n'//new_line('a')// &
        '    four = 4*n'//new_line('a')// &
        '  end function four'//new_line('a')// &
        '  subroutine bump(x)'//new_line('a')// &
        '    integer, intent(inout) :: x'//new_line('a')// &
        '    x = x + 10'//new_line('a')// &
        '  end subroutine bump'//new_line('a')// &
        '  real(8) function mul(x, y)'//new_line('a')// &
        '    real(8), intent(in) :: x, y'//new_line('a')// &
        '    mul = x*y'//new_line('a')// &
        '  end function mul'//new_line('a')// &
        'end module m4'//new_line('a')// &
        'program main'//new_line('a')// &
        '  use m4'//new_line('a')// &
        '  implicit none'//new_line('a')// &
        '  type(shape) :: s'//new_line('a')// &
        '  real :: a'//new_line('a')// &
        '  integer :: k'//new_line('a')// &
        '  s%area => circle'//new_line('a')// &
        '  s%sides => four'//new_line('a')// &
        '  s%scale => mul'//new_line('a')// &
        '  print *, s%area(3.0)'//new_line('a')// &
        '  a = 2.0*s%area(1.0) + 1.0'//new_line('a')// &
        '  print *, a, s%sides(2) + 1, s%scale(1.5d0, 2.0d0)'//new_line('a')// &
        '  s%area => square'//new_line('a')// &
        '  print *, s%area(3.0), associated(s%area)'//new_line('a')// &
        '  k = 1'//new_line('a')// &
        '  s%act => bump'//new_line('a')// &
        '  call s%act(k)'//new_line('a')// &
        '  print *, k'//new_line('a')// &
        'end program main', &
        'proc_component_call')) stop 1

    print *, 'PASS: procedure pointer component associated'
end subroutine case_test_session_proc_pointer_component_associated_compiler
