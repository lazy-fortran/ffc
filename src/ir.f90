! The intermediate representation: one list of operations for a stack of values, see docs/ir.md.
module ir
  use, intrinsic :: iso_fortran_env, only: int64
  implicit none
  private
  public :: operation, code_list, open_code, add_operation, operation_count, operation_name, operation_form, type_count, type_name
  public :: type_bytes, type_is_signed, type_is_real
  public :: t_none, t_i8, t_i16, t_i32, t_i64, t_u8, t_u16, t_u32, t_u64, t_f32, t_f64, t_x10, t_x16, t_i128, t_u128
  public :: o_procedure, o_end_procedure, o_data, o_end_data, o_zeros, o_constant, o_address, o_procedure_address, o_local, &
            o_parameter, o_load, o_store, o_assign, o_duplicate, o_discard, o_add, o_subtract, o_multiply, o_divide, &
            o_remainder, o_and, o_or, o_xor, o_shift_left, o_shift_right, o_negate, o_equal, o_not_equal, o_less, &
            o_less_equal, o_greater, o_greater_equal, o_convert, o_call, o_call_address, o_return, o_block, o_loop, o_if, &
            o_else, o_end, o_branch, o_branch_if, o_label, o_jump, o_switch, o_case, o_copy_memory, o_clear_memory, &
            o_square_root

  integer, parameter :: t_none = 0, t_i8 = 1, t_i16 = 2, t_i32 = 3, t_i64 = 4, t_u8 = 5, t_u16 = 6, t_u32 = 7, t_u64 = 8, &
                        t_f32 = 9, t_f64 = 10
  ! Numbers with 16 bytes: real ones of the Fortran kinds 10 and 16, and integers. Only ir_writer knows them. On the stack
  ! stands the address of such a number, and its operations are calls of the runtime library
  integer, parameter :: t_x10 = 11, t_x16 = 12, t_i128 = 13, t_u128 = 17
  integer, parameter :: type_count = 10
  character(len=3), parameter :: type_name(type_count) = ['i8 ', 'i16', 'i32', 'i64', 'u8 ', 'u16', 'u32', 'u64', 'f32', 'f64']
  integer, parameter :: type_bytes(17) = [1, 2, 4, 8, 1, 2, 4, 8, 4, 8, 16, 16, 16, 0, 0, 0, 16]

  type :: operation
    integer :: code
    integer :: type
    integer :: a                       ! name, label or second type
    integer(int64) :: n
  end type operation

  type :: code_list
    type(operation), allocatable :: op(:)
    integer :: count
  end type code_list

  integer, parameter :: o_procedure = 1, o_end_procedure = 2, o_data = 3, o_end_data = 4, o_zeros = 5
  integer, parameter :: o_constant = 6, o_address = 7, o_procedure_address = 8, o_local = 9, o_parameter = 10
  integer, parameter :: o_load = 11, o_store = 12, o_assign = 13, o_duplicate = 14, o_discard = 15
  integer, parameter :: o_add = 16, o_subtract = 17, o_multiply = 18, o_divide = 19, o_remainder = 20
  integer, parameter :: o_and = 21, o_or = 22, o_xor = 23, o_shift_left = 24, o_shift_right = 25, o_negate = 26
  integer, parameter :: o_equal = 27, o_not_equal = 28, o_less = 29, o_less_equal = 30, o_greater = 31, o_greater_equal = 32
  integer, parameter :: o_convert = 33, o_call = 34, o_call_address = 35, o_return = 36
  integer, parameter :: o_block = 37, o_loop = 38, o_if = 39, o_else = 40, o_end = 41, o_branch = 42, o_branch_if = 43
  integer, parameter :: o_label = 44, o_jump = 45, o_switch = 46, o_case = 47, o_copy_memory = 48, o_clear_memory = 49
  integer, parameter :: o_square_root = 50
  integer, parameter :: operation_count = 50

  character(len=17), parameter :: operation_name(operation_count) = [ &
    'procedure        ', 'end_procedure    ', 'data             ', 'end_data         ', 'zeros            ', &
    'constant         ', 'address          ', 'procedure_address', 'local            ', 'parameter        ', &
    'load             ', 'store            ', 'assign           ', 'duplicate        ', 'discard          ', &
    'add              ', 'subtract         ', 'multiply         ', 'divide           ', 'remainder        ', &
    'and              ', 'or               ', 'xor              ', 'shift_left       ', 'shift_right      ', &
    'negate           ', 'equal            ', 'not_equal        ', 'less             ', 'less_equal       ', &
    'greater          ', 'greater_equal    ', 'convert          ', 'call             ', 'call_address     ', &
    'return           ', 'block            ', 'loop             ', 'if               ', 'else             ', &
    'end              ', 'branch           ', 'branch_if        ', 'label            ', 'jump             ', &
    'switch           ', 'case             ', 'copy_memory      ', 'clear_memory     ', 'square_root      ']

  ! What stands behind the name, in this order: m name, l label, f second type, n number, t type, r type or nothing
  character(len=3), parameter :: operation_form(operation_count) = [ &
    'mn ', '   ', 'mn ', '   ', 'n  ', 'tn ', 'mn ', 'm  ', 'n  ', 'n  ', &
    't  ', 't  ', 't  ', '   ', '   ', 't  ', 't  ', 't  ', 't  ', 't  ', &
    't  ', 't  ', 't  ', 't  ', 't  ', 't  ', 't  ', 't  ', 't  ', 't  ', &
    't  ', 't  ', 'ft ', 'mnr', 'nr ', 'r  ', '   ', '   ', 'r  ', '   ', &
    '   ', 'n  ', 'n  ', 'l  ', 'l  ', 'n  ', 'nl ', '   ', '   ', 't  ']

contains

  subroutine open_code(list)
    type(code_list), intent(inout) :: list
    allocate (list%op(20000))
    list%count = 0
  end subroutine open_code

  subroutine add_operation(list, code, type, a, n)
    type(code_list), intent(inout) :: list
    integer, intent(in) :: code, type, a
    integer(int64), intent(in) :: n
    type(operation), allocatable :: larger(:)
    integer :: i
    if (list%count == size(list%op)) then
      allocate (larger(2*list%count))
      do i = 1, list%count
        larger(i) = list%op(i)
      end do
      call move_alloc(larger, list%op)
    end if
    list%count = list%count + 1
    list%op(list%count)%code = code
    list%op(list%count)%type = type
    list%op(list%count)%a = a
    list%op(list%count)%n = n
  end subroutine add_operation

  function type_is_signed(t) result(r)               ! integers
    integer, intent(in) :: t
    logical :: r
    r = t <= t_i64 .or. t == t_i128
  end function type_is_signed

  function type_is_real(t) result(r)
    integer, intent(in) :: t
    logical :: r
    r = t >= t_f32 .and. t <= t_x16
  end function type_is_real

end module ir
