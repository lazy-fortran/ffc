! fo: dispatcher
module ffc_case_test_session_class_allocatable_dummy_compiler
    implicit none
    private
    public :: case_test_session_class_allocatable_dummy_compiler
    interface
        subroutine case_test_session_class_allocatable_dummy_compiler()
        end subroutine case_test_session_class_allocatable_dummy_compiler
    end interface
end module ffc_case_test_session_class_allocatable_dummy_compiler

subroutine case_test_session_class_allocatable_dummy_compiler()
    ! A class allocatable dummy shares the actual's descriptor: an ALLOCATE
    ! in a module or an external procedure sets the caller's allocation and
    ! dynamic type (F2023 15.5.2.6).
    use ffc_test_support, only: expect_output_matches_gfortran
    implicit none
    save

    character(len=*), parameter :: nl = new_line('a')
    character(len=*), parameter :: source = &
        'module class_alloc_m'//nl// &
        '  implicit none'//nl// &
        '  type :: t'//nl// &
        '    integer :: i'//nl// &
        '  end type t'//nl// &
        '  type, extends(t) :: u'//nl// &
        '    integer :: j'//nl// &
        '  end type u'//nl// &
        'contains'//nl// &
        '  subroutine make_u(x)'//nl// &
        '    class(t), allocatable :: x'//nl// &
        '    allocate (u :: x)'//nl// &
        '    x%i = 3'//nl// &
        '  end subroutine make_u'//nl// &
        'end module class_alloc_m'//nl// &
        'program main'//nl// &
        '  use class_alloc_m'//nl// &
        '  implicit none'//nl// &
        '  interface'//nl// &
        '    subroutine make_t(x)'//nl// &
        '      use class_alloc_m'//nl// &
        '      class(t), allocatable :: x'//nl// &
        '    end subroutine make_t'//nl// &
        '  end interface'//nl// &
        '  class(t), allocatable :: a, b'//nl// &
        '  call make_u(a)'//nl// &
        '  call make_t(b)'//nl// &
        '  print *, allocated(a), allocated(b), a%i, b%i'//nl// &
        '  select type (a)'//nl// &
        '  type is (u)'//nl// &
        '    print *, ''a is u'''//nl// &
        '  class default'//nl// &
        '    print *, ''a is not u'''//nl// &
        '  end select'//nl// &
        '  select type (b)'//nl// &
        '  type is (t)'//nl// &
        '    print *, ''b is t'''//nl// &
        '  class default'//nl// &
        '    print *, ''b is not t'''//nl// &
        '  end select'//nl// &
        'end program main'//nl// &
        'subroutine make_t(x)'//nl// &
        '  use class_alloc_m, only: t'//nl// &
        '  implicit none'//nl// &
        '  class(t), allocatable :: x'//nl// &
        '  allocate (t :: x)'//nl// &
        '  x%i = 4'//nl// &
        'end subroutine make_t'

    if (.not. expect_output_matches_gfortran(source, 'class_allocatable_dummy')) &
        error stop 1
    print *, 'PASS: class allocatable dummies allocate the caller''s object'
end subroutine case_test_session_class_allocatable_dummy_compiler
