! The intermediate representation as text in the language of A2, with bytes for the instructions of x86-64 that A2 does not know.
!
! The values of a procedure stand in registers: number d in register t(mod(d - 1, 6)). If there are more than 6, and before a call,
! the lowest ones are pushed. A constant or the address of a variable is only noted until a register is needed, so most loads and
! stores are one instruction. t6 = distance from the data in the program, which cannot be changed, to their copy in memory.
! t7 = frame of the procedure: parameters from +16, variables below it.
module a2_output
  use, intrinsic :: iso_fortran_env, only: int64
  use buffers, only: buffer, open_buffer, put_byte_to, put_text, put_decimal, put_hexadecimal, put_buffer
  use names, only: name_table, put_name
  use ir, only: operation, code_list, type_bytes, type_is_signed, type_is_real, t_none, t_i8, t_i16, t_i32, t_u8, t_u16, &
                t_u32, t_u64, t_f32, o_procedure, o_end_procedure, o_data, o_end_data, o_zeros, o_constant, o_address, &
                o_procedure_address, o_local, o_parameter, o_load, o_store, o_assign, o_duplicate, o_discard, o_add, o_subtract, &
                o_multiply, o_divide, o_remainder, o_and, o_or, o_xor, o_shift_left, o_shift_right, o_negate, o_equal, &
                o_not_equal, o_less, o_less_equal, o_greater, o_greater_equal, o_convert, o_call, o_call_address, o_return, &
                o_block, o_loop, o_if, o_else, o_end, o_branch, o_branch_if, o_label, o_jump, o_switch, o_case, o_copy_memory, &
                o_clear_memory, o_square_root
  implicit none
  private
  public :: distance_behind_data, add_foreign_data, foreign_rows, foreign_limit
  public :: makes_object, move_data_text, declare_name, leave_out_data
  public :: open_a2, place_empty_data, write_a2, write_unit, close_a2, a2_text, is_library

  type(buffer) :: a2_text                            ! the output
  logical :: is_library = .false.                    ! labels and names differ from those of a program

  logical :: makes_object = .false.                  ! the text is for object_writer.f90, which has more statements
  logical, allocatable :: is_left_out(:)             ! for each name: data that are written elsewhere

  ! Registers t0 to t5 are the window of the value stack, t6 and t7 stand for data and frame as above.
  ! A procedure can give up to two of them to locals that are used often: window says how many remain
  ! for the stack. A cached local is held in its register and every store also goes to its place in
  ! the frame, so the frame is always current. At a merge of control flow and after a call the registers
  ! are unknown and the cache is invalidated; a loop remembers the cache at its head and every back
  ! edge refills what the head expects. A local whose address is taken is never cached again.
  integer :: window = 6
  integer, parameter :: value_limit = 2000, block_limit = 1000
  integer, parameter :: t6 = 6, t7 = 7
  ! What is known of a value. The number is added to the register or the frame
  integer, parameter :: v_register = 0, v_constant = 1, v_frame = 2, v_cached = 3
  ! v_cached: a local in a register of the cache, number = its byte in the local memory
  integer, parameter :: cache_count = 2
  integer(int64) :: cache_place(cache_count)         ! byte of the local, -1: none or address taken
  integer :: cache_register(cache_count)             ! its register, window to 5
  logical :: cache_valid(cache_count)                ! the register holds the present value
  integer :: cache_type(cache_count)                 ! the access type a slot serves, 0: not yet known
  integer :: kind(value_limit)
  integer(int64) :: number(value_limit)
  integer :: depth, pushed                           ! number of values, those of them on the stack
  integer :: condition                               ! of the comparison just before a jump, as in its instruction, or 0

  integer :: blocks                                  ! open blocks, loops and ifs
  integer :: block_code(block_limit), block_start(block_limit), block_end(block_limit), block_depth(block_limit)
  integer(int64) :: block_head_place(block_limit*cache_count)    ! cache at the head of a loop, per block and slot
  logical :: block_head_valid(block_limit*cache_count)
  integer :: labels, label_base                      ! labels made here, first label of the present list

  type(buffer) :: data_text, relocations             ! written behind all procedures
  integer(int64) :: data_bytes, frame
  logical :: in_data

  ! Large data without any value need not stand in the program. They follow the other data in memory, which is zero there
  integer(int64), parameter :: large = 4096
  integer(int64), allocatable :: empty_place(:)      ! for each name: distance from the end of the other data, -1: not such data
  integer(int64) :: empty_bytes

  ! Variables that a file of C defines. empty_place = -1 - number
  integer, parameter :: foreign_limit = 1000
  integer :: foreign_name(foreign_limit), foreign_label(foreign_limit), foreign_count = 0      ! data here, name in C
  integer(int64) :: foreign_offset(foreign_limit)    ! where the variable begins in the data
  logical :: has_underscore(foreign_limit)           ! behind the name in C
  type(buffer) :: foreign_rows                       ! places for the object file, as in c_calls
  integer :: foreign_uses

contains

  subroutine open_a2()
    integer :: s
    call open_buffer(a2_text, 65536)
    call open_buffer(data_text, 65536)
    call open_buffer(relocations, 65536)
    do s = 1, cache_count
      cache_place(s) = -1
      cache_valid(s) = .false.
      cache_type(s) = 0
    end do
    if (makes_object) return
    call put_text(data_text, ':data_start')
    call put_byte_to(data_text, 10)
    data_bytes = 0
    call put_zeros(8_int64)                          ! the address of the table of operations
    labels = 0
    label_base = 0
    in_data = .false.
    empty_bytes = 0
    foreign_uses = 0
    call open_buffer(foreign_rows, 1000)
  end subroutine open_a2

  subroutine close_a2()                              ! behind the data stands how much empty memory they need
    integer :: i
    if (makes_object) then
      call put_buffer(a2_text, data_text)
      return
    end if
    call align(8_int64)
    call put_buffer(a2_text, data_text)
    call line(':data_end')
    do i = 1, 8
      call put_hexadecimal(a2_text, ishft(empty_bytes, 8 - 8*i), 2)
      call put_byte_to(a2_text, 32)
    end do
    call put_byte_to(a2_text, 10)
    call line(':relocations')
    call put_buffer(a2_text, relocations)
    call line(':relocations_end')
  end subroutine close_a2

  subroutine declare_name(word, table, name)         ! .global or .weak: for other object files
    character(len=*), intent(in) :: word
    type(name_table), intent(in) :: table
    integer, intent(in) :: name
    call put_text(a2_text, word)
    call put_name(a2_text, table, name)
    call put_byte_to(a2_text, 10)
  end subroutine declare_name

  subroutine move_data_text(out)
    type(buffer), intent(inout) :: out
    call put_buffer(out, data_text)
    data_text%length = 0
  end subroutine move_data_text

  subroutine leave_out_data(table, name)             ! before anything is written
    type(name_table), intent(in) :: table
    integer, intent(in) :: name
    integer :: i
    if (.not. allocated(is_left_out)) then
      allocate (is_left_out(table%count))
      do i = 1, table%count
        is_left_out(i) = .false.
      end do
    end if
    is_left_out(name) = .true.
  end subroutine leave_out_data

  ! For a program whose data are all in one list, before anything is written
  subroutine place_empty_data(list, table)
    type(code_list), intent(in) :: list
    type(name_table), intent(in) :: table
    integer(int64) :: alignment
    integer :: i
    allocate (empty_place(table%count))
    do i = 1, table%count
      empty_place(i) = -1
    end do
    do i = 1, list%count - 2
      if (list%op(i)%code /= o_data .or. list%op(i + 1)%code /= o_zeros .or. list%op(i + 2)%code /= o_end_data) cycle
      if (list%op(i + 1)%n < large) cycle
      alignment = list%op(i)%n
      empty_bytes = alignment*((empty_bytes + alignment - 1)/alignment)
      empty_place(list%op(i)%a) = empty_bytes
      empty_bytes = empty_bytes + list%op(i + 1)%n
    end do
    do i = 1, foreign_count
      empty_place(foreign_name(i)) = -1 - i
    end do
  end subroutine place_empty_data

  function is_empty(name) result(answer)
    integer, intent(in) :: name
    logical :: answer
    answer = .false.
    if (allocated(empty_place)) answer = empty_place(name) >= 0
  end function is_empty

  subroutine add_foreign_data(name, label, offset, ends_with_underscore)
    integer, intent(in) :: name, label
    integer(int64), intent(in) :: offset
    logical, intent(in) :: ends_with_underscore
    foreign_count = foreign_count + 1
    foreign_name(foreign_count) = name
    foreign_label(foreign_count) = label
    foreign_offset(foreign_count) = offset
    has_underscore(foreign_count) = ends_with_underscore
  end subroutine add_foreign_data

  function foreign_number(name) result(i)            ! 0: the program has these data
    integer, intent(in) :: name
    integer :: i
    i = 0
    if (.not. allocated(empty_place)) return
    if (empty_place(name) < -1) i = int(-1 - empty_place(name))
  end function foreign_number

  subroutine load_foreign_address(r, i, table)       ! from the table of the linker
    integer, intent(in) :: r, i
    type(name_table), intent(in) :: table
    foreign_uses = foreign_uses + 1
    call put_text(a2_text, '4c 8b ')                 ! mov r, [rip + n]
    call put_hexadecimal(a2_text, int(5 + 8*r, int64), 2)
    call put_byte_to(a2_text, 10)
    call put_text(a2_text, ':foreign_data.')
    call put_decimal(a2_text, int(foreign_uses, int64))
    call put_byte_to(a2_text, 10)
    call line('00 00 00 00')
    call put_text(foreign_rows, '01 >foreign_data.')
    call put_decimal(foreign_rows, int(foreign_uses, int64))
    call put_text(foreign_rows, ' "')
    call put_name(foreign_rows, table, foreign_label(i))
    if (has_underscore(i)) call put_text(foreign_rows, '_')
    call put_text(foreign_rows, '" 00')
    call put_byte_to(foreign_rows, 10)
  end subroutine load_foreign_address

  function distance_behind_data(name) result(distance)        ! -1: the data with this name stand in the program
    integer, intent(in) :: name
    integer(int64) :: distance
    distance = -1
    if (is_empty(name)) distance = empty_place(name)
  end function distance_behind_data

  subroutine write_a2(list, table)
    type(code_list), intent(in) :: list
    type(name_table), intent(in) :: table
    integer :: i, highest
    highest = 0
    do i = 1, list%count
      if (list%op(i)%code == o_label) highest = max(highest, list%op(i)%a)
    end do
    call write_unit(list, 1, list%count, table)
    label_base = label_base + highest
  end subroutine write_a2

  subroutine write_unit(list, first, last, table)    ! one procedure or data, or several
    type(code_list), intent(in) :: list
    integer, intent(in) :: first, last
    type(name_table), intent(in) :: table
    integer :: i
    logical :: skipped
    skipped = .false.
    condition = 0
    do i = first, last
      if (list%op(i)%code == o_data) in_data = .true.
      if (in_data) then
        if (list%op(i)%code == o_data) skipped = is_empty(list%op(i)%a) .or. foreign_number(list%op(i)%a) > 0
        if (list%op(i)%code == o_data .and. allocated(is_left_out)) skipped = is_left_out(list%op(i)%a)
        if (.not. skipped .and. makes_object) call write_object_data(list%op(i), table)
        if (.not. skipped .and. .not. makes_object) call write_data(list%op(i), table)
      else
        call write_operation(list, i, table)
      end if
      if (list%op(i)%code == o_end_data) in_data = .false.
    end do
  end subroutine write_unit

  ! ------ Data

  subroutine align(bytes)
    integer(int64), intent(in) :: bytes
    if (mod(data_bytes, bytes) /= 0) call put_zeros(bytes - mod(data_bytes, bytes))
  end subroutine align

  subroutine put_zeros(count)
    integer(int64), intent(in) :: count
    if (count == 0) return
    call put_text(data_text, 'zeros ')
    call put_hexadecimal(data_text, count, 0)
    call put_byte_to(data_text, 10)
    data_bytes = data_bytes + count
  end subroutine put_zeros

  subroutine write_data(op, table)
    type(operation), intent(in) :: op
    type(name_table), intent(in) :: table
    integer :: i
    select case (op%code)
    case (o_data)
      call align(op%n)
      call put_text(data_text, ':')
      call put_name(data_text, table, op%a)
    case (o_zeros)
      call put_zeros(op%n)
      return
    case (o_constant)
      do i = 1, type_bytes(op%type)
        call put_hexadecimal(data_text, ishft(op%n, 8 - 8*i), 2)
        call put_byte_to(data_text, 32)
      end do
      data_bytes = data_bytes + type_bytes(op%type)
    case (o_address, o_procedure_address)            ! the start of the program puts the address here: distance, number
      call put_text(data_text, '>')
      call put_name(data_text, table, op%a)
      do i = 1, 4
        call put_byte_to(data_text, 32)
        call put_hexadecimal(data_text, ishft(op%n, 8 - 8*i), 2)
      end do
      do i = 1, 4
        call put_hexadecimal(relocations, ishft(data_bytes, 8 - 8*i), 2)
        call put_byte_to(relocations, 32)
      end do
      if (op%code == o_address) then
        call put_text(relocations, '01 00 00 00')
      else
        call put_text(relocations, '00 00 00 00')
      end if
      call put_byte_to(relocations, 10)
      data_bytes = data_bytes + 8
    end select
    call put_byte_to(data_text, 10)
  end subroutine write_data

  subroutine write_object_data(op, table)
    type(operation), intent(in) :: op
    type(name_table), intent(in) :: table
    integer :: i
    select case (op%code)
    case (o_data)
      call put_text(data_text, '.data ')
      call put_name(data_text, table, op%a)
      call put_byte_to(data_text, 32)
      call put_hexadecimal(data_text, op%n, 0)
    case (o_end_data)
      call put_text(data_text, '.end')
    case (o_zeros)
      if (op%n == 0) return
      call put_text(data_text, 'zeros ')
      call put_hexadecimal(data_text, op%n, 0)
    case (o_constant)
      do i = 1, type_bytes(op%type)
        call put_hexadecimal(data_text, ishft(op%n, 8 - 8*i), 2)
        call put_byte_to(data_text, 32)
      end do
    case (o_address, o_procedure_address)
      call put_text(data_text, '.word ')
      call put_name(data_text, table, op%a)
      call put_byte_to(data_text, 32)
      call put_hexadecimal(data_text, op%n, 0)
    end select
    call put_byte_to(data_text, 10)
  end subroutine write_object_data

  ! ------ Lines of the output

  subroutine line(text)
    character(len=*), intent(in) :: text
    call put_text(a2_text, text)
    call put_byte_to(a2_text, 10)
  end subroutine line

  subroutine put_register(r)
    integer, intent(in) :: r
    call put_text(a2_text, ' t')
    call put_byte_to(a2_text, 48 + r)
  end subroutine put_register

  subroutine instruction1(word, a)
    character(len=*), intent(in) :: word
    integer, intent(in) :: a
    call put_text(a2_text, word)
    call put_register(a)
    call put_byte_to(a2_text, 10)
  end subroutine instruction1

  subroutine instruction2(word, a, b)
    character(len=*), intent(in) :: word
    integer, intent(in) :: a, b
    call put_text(a2_text, word)
    call put_register(a)
    call put_register(b)
    call put_byte_to(a2_text, 10)
  end subroutine instruction2

  subroutine instruction_number(word, a, n)          ! 32 bits
    character(len=*), intent(in) :: word
    integer, intent(in) :: a
    integer(int64), intent(in) :: n
    call put_text(a2_text, word)
    call put_register(a)
    call put_byte_to(a2_text, 32)
    call put_hexadecimal(a2_text, iand(n, 4294967295_int64), 0)
    call put_byte_to(a2_text, 10)
  end subroutine instruction_number

  subroutine set_register(a, n)
    integer, intent(in) :: a
    integer(int64), intent(in) :: n
    call put_text(a2_text, 'set')
    call put_register(a)
    call put_byte_to(a2_text, 32)
    call put_hexadecimal(a2_text, n, 0)
    call put_byte_to(a2_text, 10)
  end subroutine set_register

  subroutine drop_stack(count)
    integer, intent(in) :: count
    if (count == 0) return
    call put_text(a2_text, 'drop ')
    call put_hexadecimal(a2_text, 8_int64*count, 0)
    call put_byte_to(a2_text, 10)
  end subroutine drop_stack

  subroutine put_label(word, n)
    character(len=*), intent(in) :: word
    integer, intent(in) :: n
    call put_text(a2_text, word)
    call put_decimal(a2_text, int(n, int64))
    if (is_library) call put_text(a2_text, 'x')
    call put_byte_to(a2_text, 10)
  end subroutine put_label

  ! Bytes, the last of them with the two registers r and m, of 0 to 7, in an instruction for registers
  subroutine bytes(text, r, m)
    character(len=*), intent(in) :: text
    integer, intent(in) :: r, m
    call put_text(a2_text, text)
    call put_byte_to(a2_text, 32)
    call put_hexadecimal(a2_text, int(192 + 8*r + m, int64), 2)
    call put_byte_to(a2_text, 10)
  end subroutine bytes

  subroutine memory_bytes(text, r, base, distance)   ! the same with register r and the memory at base + distance
    character(len=*), intent(in) :: text
    integer, intent(in) :: r, base
    integer(int64), intent(in) :: distance
    integer :: i
    call put_text(a2_text, text)
    call put_byte_to(a2_text, 32)
    call put_hexadecimal(a2_text, int(128 + 8*r + base, int64), 2)
    if (base == 4) call put_text(a2_text, ' 24')
    do i = 1, 4
      call put_byte_to(a2_text, 32)
      call put_hexadecimal(a2_text, ishft(distance, 8 - 8*i), 2)
    end do
    call put_byte_to(a2_text, 10)
  end subroutine memory_bytes

  ! ------ Values

  function register_of(d) result(r)
    integer, intent(in) :: d
    integer :: r
    r = mod(d - 1, window)
  end function register_of

  function is_small(n) result(r)                     ! 32 bits with sign are enough
    integer(int64), intent(in) :: n
    logical :: r
    r = n >= -2147483647 .and. n <= 2147483647
  end function is_small

  subroutine add_value(new_kind, n)
    integer, intent(in) :: new_kind
    integer(int64), intent(in) :: n
    if (depth - pushed == window) call push_values(pushed + 1)
    depth = depth + 1
    kind(depth) = new_kind
    number(depth) = n
  end subroutine add_value

  subroutine push_values(last)                       ! all up to the last one. What is known of a value stays true
    integer, intent(in) :: last
    integer :: old_kind
    integer(int64) :: old_number
    do while (pushed < last)
      pushed = pushed + 1
      old_kind = kind(pushed)
      old_number = number(pushed)
      call to_register(pushed)
      call instruction1('push', register_of(pushed))
      if (old_kind /= v_register) then
        kind(pushed) = old_kind
        number(pushed) = old_number
      end if
    end do
  end subroutine push_values

  subroutine need_values(count)                      ! that many are not on the stack
    integer, intent(in) :: count
    do while (pushed > depth - count)
      if (kind(pushed) == v_register) call instruction1('pop', register_of(pushed))
      if (kind(pushed) /= v_register) call drop_stack(1)
      pushed = pushed - 1
    end do
  end subroutine need_values

  subroutine to_register(d)
    integer, intent(in) :: d
    integer :: r
    integer(int64) :: addend
    r = register_of(d)
    addend = number(d)
    select case (kind(d))
    case (v_constant)
      call set_register(r, number(d))
    case (v_frame)
      call instruction2('copy', r, t7)
    case (v_cached)
      call instruction2('copy', r, t7)
      addend = number(d) - frame
    end select
    if (kind(d) /= v_constant .and. addend /= 0) call instruction_number('add_number', r, addend)
    kind(d) = v_register
    number(d) = 0
  end subroutine to_register

  subroutine use_values(count)
    integer, intent(in) :: count
    integer :: d
    call need_values(count)
    do d = depth - count + 1, depth
      call drop_value_slot(d)               ! a materialised address can be written through
      call to_register(d)
    end do
  end subroutine use_values

  subroutine find_place(d, base, distance)           ! of the memory whose address is value d
    integer, intent(in) :: d
    integer, intent(out) :: base
    integer(int64), intent(out) :: distance
    base = register_of(d)
    if (kind(d) == v_constant) call to_register(d)
    if (kind(d) == v_frame .or. kind(d) == v_cached) base = t7
    distance = number(d)
    if (kind(d) == v_cached) distance = number(d) - frame
  end subroutine find_place

  ! ------ Cached locals

  function cacheable(type) result(ok)                 ! types whose values a register can hold in canonical form
    integer, intent(in) :: type
    logical :: ok
    ok = .not. type_is_real(type) .and. (type == t_i32 .or. type_bytes(type) == 8)
  end function cacheable

  function slot_of(d) result(s)                      ! cache slot of the local that value d addresses
    integer, intent(in) :: d
    integer :: s, k
    s = 0
    if (kind(d) /= v_cached) return
    do k = 1, cache_count
      if (cache_place(k) == number(d)) then
        s = k
        return
      end if
    end do
  end function slot_of

  subroutine drop_slot(s)                            ! never cached again: its address was taken
    integer, intent(in) :: s
    cache_place(s) = -1                              ! stores go through, the frame is always current
  end subroutine drop_slot

  subroutine invalidate_slots()                      ! at a merge of control flow the registers are unknown
    integer :: s
    do s = 1, cache_count
      cache_valid(s) = .false.
    end do
  end subroutine invalidate_slots

  subroutine refill_head(b)                          ! a back edge must leave what the head of the loop expects
    integer, intent(in) :: b
    integer :: s
    do s = 1, cache_count
      if (block_head_valid((b - 1)*cache_count + s) .and. .not. cache_valid(s)) then
        if (cache_type(s) /= 0) then
          call load(cache_type(s), cache_register(s), t7, block_head_place((b - 1)*cache_count + s) - frame)
        end if
      end if
    end do
  end subroutine refill_head

  subroutine drop_value_slot(d)                      ! the address of value d escapes into a register
    integer, intent(in) :: d
    integer :: k
    if (kind(d) /= v_cached) return
    k = slot_of(d)
    if (k > 0) call drop_slot(k)
  end subroutine drop_value_slot

  subroutine choose_cached(list, first)              ! locals used often get a register each
    type(code_list), intent(in) :: list
    integer, intent(in) :: first
    integer(int64) :: place(256), chosen(cache_count)
    integer :: score(256)
    integer :: counts, j, k, s, open_blocks, is_loop(block_limit), best, best_score, assigned, code
    counts = 0
    open_blocks = 0
    do s = 1, 256
      place(s) = -1
      score(s) = 0
    end do
    do s = 1, cache_count
      chosen(s) = -1
    end do
    j = first + 1
    do while (j <= list%count)
      code = list%op(j)%code
      if (code == o_end_procedure) exit
      if (code == o_block .or. code == o_loop .or. code == o_if) then
        open_blocks = open_blocks + 1
        is_loop(open_blocks) = 0
        if (code == o_loop) is_loop(open_blocks) = 1
      else if (code == o_end) then
        open_blocks = max(0, open_blocks - 1)
      else if (code == o_local) then
        k = 0
        do s = 1, counts
          if (place(s) == list%op(j)%n) k = s
        end do
        if (k == 0 .and. counts < 256) then
          counts = counts + 1
          k = counts
          place(k) = list%op(j)%n
          score(k) = 0
        end if
        if (k > 0) then
          score(k) = score(k) + 1
          do s = 1, open_blocks
            if (is_loop(s) == 1) score(k) = score(k) + 8
          end do
          ! a read right after the address is the pattern that pays most
          if (j < list%count) then
            if (list%op(j + 1)%code == o_load) then
              if (cacheable(list%op(j + 1)%type)) score(k) = score(k) + 2
            end if
          end if
        end if
      end if
      j = j + 1
    end do
    assigned = 0
    do s = 1, cache_count
      best = 0
      best_score = 5                                  ! at least this many uses pay for a register
      do k = 1, counts
        if (score(k) > best_score) then
          best = k
          best_score = score(k)
        end if
      end do
      if (best == 0) exit
      assigned = assigned + 1
      chosen(assigned) = place(best)
      score(best) = 0
    end do
    window = 6 - assigned
    do s = 1, cache_count
      cache_place(s) = -1
      cache_valid(s) = .false.
      cache_type(s) = 0
    end do
    do s = 1, assigned
      cache_place(s) = chosen(s)
      cache_register(s) = window + s - 1
    end do
  end subroutine choose_cached

  ! ------ Operations

  subroutine write_operation(list, i, table)
    type(code_list), intent(in) :: list
    integer, intent(in) :: i
    type(name_table), intent(in) :: table
    integer :: code, type, r, base, k, s
    integer(int64) :: n, distance
    logical :: jump_follows
    code = list%op(i)%code
    type = list%op(i)%type
    n = list%op(i)%n
    select case (code)
    case (o_procedure)
      if (makes_object) call put_text(a2_text, '.procedure ')
      if (.not. makes_object) call put_text(a2_text, ':')
      call put_name(a2_text, table, list%op(i)%a)
      call put_byte_to(a2_text, 10)
      call instruction1('push', t7)
      call instruction1('stack_to', t7)
      frame = iand(n + 7, -8_int64)
      if (frame > 0) then
        call put_text(a2_text, 'reserve ')
        call put_hexadecimal(a2_text, frame, 0)
        call put_byte_to(a2_text, 10)
      end if
      depth = 0
      pushed = 0
      blocks = 0
      call choose_cached(list, i)
    case (o_end_procedure)
      if (list%op(i - 1)%code /= o_return) call leave_procedure()
    case (o_constant)
      call add_value(v_constant, n)
    case (o_local)
      k = 0
      do s = 1, cache_count
        if (cache_place(s) == n) k = s
      end do
      if (k > 0) then
        call add_value(v_cached, n)
      else
        call add_value(v_frame, n - frame)
      end if
    case (o_parameter)
      call add_value(v_frame, 16 + 8*n)
    case (o_address, o_procedure_address)
      call add_value(v_register, 0_int64)
      r = register_of(depth)
      k = foreign_number(list%op(i)%a)
      if (k > 0) then
        call load_foreign_address(r, k, table)
        number(depth) = n - foreign_offset(k)
        return
      end if
      call put_text(a2_text, 'address')
      call put_register(r)
      call put_byte_to(a2_text, 32)
      if (is_empty(list%op(i)%a)) then
        call put_text(a2_text, 'data_end')
        n = n + empty_place(list%op(i)%a)
      else
        call put_name(a2_text, table, list%op(i)%a)
      end if
      call put_byte_to(a2_text, 10)
      if (code == o_address .and. .not. makes_object) call instruction2('add', r, t6)
      number(depth) = n
    case (o_load)
      call need_values(1)
      k = slot_of(depth)
      if (k > 0) then
        if (cache_type(k) == 0) then
          if (cacheable(type)) cache_type(k) = type
        end if
        if (cache_type(k) == 0 .or. type /= cache_type(k)) call drop_slot(k)
      end if
      k = slot_of(depth)
      if (k > 0) then
        if (cache_valid(k)) then
          call instruction2('copy', register_of(depth), cache_register(k))
          kind(depth) = v_register
          number(depth) = 0
          return
        end if
      end if
      call find_place(depth, base, distance)
      call load(type, register_of(depth), base, distance)
      k = slot_of(depth)
      if (k > 0) then
        if (type == cache_type(k)) then
          call instruction2('copy', cache_register(k), register_of(depth))
          cache_valid(k) = .true.
        end if
      end if
      kind(depth) = v_register
      number(depth) = 0
    case (o_store, o_assign)
      call need_values(2)
      call drop_value_slot(depth)
      call to_register(depth)
      k = slot_of(depth - 1)
      if (k > 0) then
        if (cache_type(k) == 0) then
          if (cacheable(type)) cache_type(k) = type
        end if
        if (cache_type(k) == 0 .or. type /= cache_type(k)) call drop_slot(k)
      end if
      k = slot_of(depth - 1)
      if (k > 0) then
        if (cache_valid(k)) then
          call instruction2('copy', cache_register(k), register_of(depth))
          if (cache_type(k) == t_i32) call instruction1('extend32', cache_register(k))
          call store(type, register_of(depth), t7, cache_place(k) - frame)
          if (code == o_assign) then
            call instruction2('copy', register_of(depth - 1), register_of(depth))
            kind(depth - 1) = v_register
            number(depth - 1) = 0
            depth = depth - 1
          else
            depth = depth - 2
          end if
          return
        end if
      end if
      call find_place(depth - 1, base, distance)
      call store(type, register_of(depth), base, distance)
      k = slot_of(depth - 1)
      if (k > 0) then
        if (type == cache_type(k)) then
          call instruction2('copy', cache_register(k), register_of(depth))
          if (cache_type(k) == t_i32) call instruction1('extend32', cache_register(k))
          cache_valid(k) = .true.
        end if
      end if
      if (code == o_assign) then
        call instruction2('copy', register_of(depth - 1), register_of(depth))
        kind(depth - 1) = v_register
        number(depth - 1) = 0
        depth = depth - 1
      else
        depth = depth - 2
      end if
    case (o_duplicate)
      call need_values(1)
      call add_value(kind(depth), number(depth))
      if (kind(depth) == v_register) call instruction2('copy', register_of(depth), register_of(depth - 1))
    case (o_discard)
      call need_values(1)
      depth = depth - 1
    case (o_add, o_subtract)
      call need_values(2)
      if (kind(depth) == v_constant .and. type_bytes(type) == 8 .and. .not. type_is_real(type)) then
        distance = 0
        if (is_small(number(depth)) .and. kind(depth - 1) /= v_constant) distance = number(depth)
        if (code == o_subtract) distance = -distance
        if (distance /= 0) then
          distance = distance + number(depth - 1)
          if (is_small(distance)) then
            number(depth - 1) = distance
            depth = depth - 1
            return
          end if
        end if
      end if
      call calculate(code, type)
    case (o_multiply, o_divide, o_remainder, o_and, o_or, o_xor, o_shift_left, o_shift_right)
      call calculate(code, type)
    case (o_negate)
      call use_values(1)
      r = register_of(depth)
      if (type_is_real(type)) then                   ! btc: the sign bit
        call bytes('49 0f ba', 7, r)
        call put_hexadecimal(a2_text, 8_int64*type_bytes(type) - 1, 2)
        call put_byte_to(a2_text, 10)
      else
        call bytes('49 f7', 3, r)                    ! neg
        call wrap(type, r)
      end if
    case (o_square_root)
      call use_values(1)
      r = register_of(depth)
      call load_reals(r, r)
      call real_instruction(type, '0f 51 c1')
      call bytes('66 49 0f 7e', 0, r)
    case (o_equal, o_not_equal, o_less, o_less_equal, o_greater, o_greater_equal)
      jump_follows = list%op(i + 1)%code == o_if .or. list%op(i + 1)%code == o_branch_if
      call compare(code, type, jump_follows)
    case (o_convert)
      call convert(list%op(i)%a, type)
    case (o_call, o_call_address)
      if (code == o_call_address) then
        call use_values(1)
        r = register_of(depth)
        depth = depth - 1
      end if
      do s = depth - int(n) + 1, depth     ! addresses passed to the call escape
        call drop_value_slot(s)
      end do
      call push_values(depth)
      if (code == o_call_address) then
        call instruction1('call_address', r)
      else
        call put_text(a2_text, 'call ')
        call put_name(a2_text, table, list%op(i)%a)
        call put_byte_to(a2_text, 10)
      end if
      call drop_stack(int(n))
      depth = depth - int(n)
      pushed = depth
      call invalidate_slots()              ! the call destroys the registers of the cache
      if (type /= t_none) then
        call add_value(v_register, 0_int64)
        if (register_of(depth) /= 0) call instruction2('copy', register_of(depth), 0)
      end if
    case (o_return)
      if (type /= t_none) then
        call use_values(1)
        if (register_of(depth) /= 0) call instruction2('copy', 0, register_of(depth))
        depth = depth - 1
      end if
      call leave_procedure()
    case (o_block, o_loop, o_if)
      if (code == o_if) then
        if (condition == 0) then
          call use_values(1)
          call push_values(depth - 1)
        end if
        depth = depth - 1
      end if
      call push_values(depth)
      blocks = blocks + 1
      block_code(blocks) = code
      block_depth(blocks) = depth
      block_start(blocks) = labels + 1               ! of an if: the else
      block_end(blocks) = labels + 2
      labels = labels + 2
      if (code == o_loop) then
        call put_label(':', block_start(blocks))
        do s = 1, cache_count                         ! back edges refill what this head expects
          block_head_place((blocks - 1)*cache_count + s) = cache_place(s)
          block_head_valid((blocks - 1)*cache_count + s) = cache_valid(s)
        end do
      end if
      if (code == o_if) call jump_if(.false., register_of(depth + 1), block_start(blocks))
    case (o_else)
      call end_of_part(blocks)
      call put_label('jump ', block_end(blocks))
      call put_label(':', block_start(blocks))
      call invalidate_slots()              ! the condition and the then part arrive here
      block_code(blocks) = o_else
    case (o_end)
      k = depth - block_depth(blocks)
      call end_of_part(blocks)
      if (block_code(blocks) == o_if) call put_label(':', block_start(blocks))
      if (block_code(blocks) /= o_loop) call put_label(':', block_end(blocks))
      call invalidate_slots()              ! branches and the finished part arrive here
      depth = depth + k
      blocks = blocks - 1
    case (o_branch, o_branch_if)
      call branch(code, blocks - int(n))
    case (o_label)
      call put_label(':l', label_base + list%op(i)%a)
      call invalidate_slots()              ! jumps arrive here from unknown states
    case (o_jump)
      call drop_stack(pushed)
      call put_label('jump l', label_base + list%op(i)%a)
      call invalidate_slots()
    case (o_switch)
      call use_values(1)
      depth = depth - 1
      call push_values(depth)
      labels = labels + 1
      k = labels
      call search_case(list, i + 1, i + int(n), register_of(depth + 1), k)
      call put_label(':', k)
    case (o_case)                                    ! part of switch
    case (o_copy_memory)
      call use_values(3)
      call bytes('4c 89', register_of(depth - 2), 7) ! mov rdi, to. mov rsi, from. mov rcx, count
      call bytes('4c 89', register_of(depth - 1), 6)
      call bytes('4c 89', register_of(depth), 1)
      call line('f3 a4')
      depth = depth - 3
    case (o_clear_memory)
      call use_values(2)
      call bytes('4c 89', register_of(depth - 1), 7)
      call bytes('4c 89', register_of(depth), 1)
      call line('31 c0 f3 aa')
      depth = depth - 2
    end select
  end subroutine write_operation

  subroutine leave_procedure()
    call instruction1('stack_from', t7)
    call instruction1('pop', t7)
    call line('return')
  end subroutine leave_procedure

  subroutine load(type, r, base, distance)
    integer, intent(in) :: type, r, base
    integer(int64), intent(in) :: distance
    select case (type)
    case (t_i8)
      call memory_bytes('4d 0f be', r, base, distance)
    case (t_i16)
      call memory_bytes('4d 0f bf', r, base, distance)
    case (t_u16)
      call memory_bytes('4d 0f b7', r, base, distance)
    case (t_u32, t_f32)
      call memory_bytes('45 8b', r, base, distance)
    case (t_u8)
      call access('load8', r, base, distance)
    case (t_i32)
      call access('load32', r, base, distance)
    case default
      call access('load64', r, base, distance)
    end select
  end subroutine load

  subroutine store(type, r, base, distance)
    integer, intent(in) :: type, r, base
    integer(int64), intent(in) :: distance
    select case (type_bytes(type))
    case (1)
      call access('store8', r, base, distance)
    case (2)
      call memory_bytes('66 45 89', r, base, distance)
    case (4)
      call access('store32', r, base, distance)
    case default
      call access('store64', r, base, distance)
    end select
  end subroutine store

  subroutine access(word, r, base, distance)
    character(len=*), intent(in) :: word
    integer, intent(in) :: r, base
    integer(int64), intent(in) :: distance
    call put_text(a2_text, word)
    call put_register(r)
    call instruction_number('', base, distance)
  end subroutine access

  ! Every integer stands in its register as a number with 64 bits. After a calculation the bits above its type are corrected
  subroutine wrap(type, r)
    integer, intent(in) :: type, r
    select case (type)
    case (t_i8)
      call bytes('4d 0f be', r, r)
    case (t_i16)
      call bytes('4d 0f bf', r, r)
    case (t_i32)
      call instruction1('extend32', r)
    case (t_u8)
      call bytes('4d 0f b6', r, r)
    case (t_u16)
      call bytes('4d 0f b7', r, r)
    case (t_u32)
      call bytes('45 89', r, r)
    end select
  end subroutine wrap

  subroutine load_reals(x, y)                        ! xmm0 = x, xmm1 = y
    integer, intent(in) :: x, y
    call bytes('66 49 0f 6e', 0, x)
    call bytes('66 49 0f 6e', 1, y)
  end subroutine load_reals

  subroutine real_instruction(type, text)            ! the first byte tells the type
    integer, intent(in) :: type
    character(len=*), intent(in) :: text
    if (type == t_f32) then
      call put_text(a2_text, 'f3 ')
    else
      call put_text(a2_text, 'f2 ')
    end if
    call line(text)
  end subroutine real_instruction

  subroutine calculate(code, type)
    integer, intent(in) :: code, type
    integer :: x, y
    call use_values(2)
    x = register_of(depth - 1)
    y = register_of(depth)
    depth = depth - 1
    if (type_is_real(type)) then
      call load_reals(x, y)
      select case (code)
      case (o_add)
        call real_instruction(type, '0f 58 c1')
      case (o_subtract)
        call real_instruction(type, '0f 5c c1')
      case (o_multiply)
        call real_instruction(type, '0f 59 c1')
      case (o_divide)
        call real_instruction(type, '0f 5e c1')
      end select
      call bytes('66 49 0f 7e', 0, x)
      return
    end if
    select case (code)
    case (o_add)
      call instruction2('add', x, y)
    case (o_subtract)
      call instruction2('subtract', x, y)
    case (o_multiply)
      call instruction2('multiply', x, y)
    case (o_and)
      call instruction2('and', x, y)
    case (o_or)
      call instruction2('or', x, y)
    case (o_xor)
      call instruction2('xor', x, y)
    case (o_shift_left)
      call instruction2('shift_left', x, y)
    case (o_shift_right)
      if (type_is_signed(type)) then
        call bytes('4c 89', y, 1)                    ! mov rcx, y. sar x, cl
        call bytes('49 d3', 7, x)
      else
        call instruction2('shift_right', x, y)
      end if
    case default
      if (type == t_u64) then
        call bytes('4c 89', x, 0)                    ! mov rax, x. xor edx, edx. div y
        call bytes('31 d2 49 f7', 6, y)
        if (code == o_divide) call bytes('49 89', 0, x)
        if (code == o_remainder) call bytes('49 89', 2, x)
      else if (code == o_divide) then
        call instruction2('divide', x, y)
      else
        call instruction2('remainder', x, y)
      end if
    end select
    select case (code)
    case (o_add, o_subtract, o_multiply, o_divide, o_shift_left)
      call wrap(type, x)
    end select
  end subroutine calculate

  subroutine compare(code, type, jump_follows)
    integer, intent(in) :: code, type
    logical, intent(in) :: jump_follows
    integer :: x, y
    if (jump_follows) call push_values(depth - 2)    ! this would change the flags later
    call need_values(2)
    call drop_value_slot(depth - 1)
    call to_register(depth - 1)
    x = register_of(depth - 1)
    y = register_of(depth)
    if (type_is_real(type)) then
      call drop_value_slot(depth)
      call to_register(depth)
      depth = depth - 1
      if (code == o_greater .or. code == o_greater_equal) then
        call load_reals(y, x)
      else
        call load_reals(x, y)
      end if
      select case (code)                             ! cmpss, cmpsd: all bits 1 or 0
      case (o_equal)
        call real_instruction(type, '0f c2 c1 00')
      case (o_not_equal)
        call real_instruction(type, '0f c2 c1 04')
      case (o_less, o_greater)
        call real_instruction(type, '0f c2 c1 01')
      case default
        call real_instruction(type, '0f c2 c1 02')
      end select
      call bytes('66 49 0f 7e', 0, x)
      call bytes('49 83', 4, x)                      ! and x, 1
      call line('01')
      return
    end if
    if (kind(depth) == v_constant .and. is_small(number(depth))) then
      call compare_number(x, number(depth))
    else
      call drop_value_slot(depth)
      call to_register(depth)
      call bytes('4d 39', y, x)                      ! cmp x, y
    end if
    depth = depth - 1
    select case (code)
    case (o_equal)
      condition = 4
    case (o_not_equal)
      condition = 5
    case (o_less)
      condition = 12
    case (o_less_equal)
      condition = 14
    case (o_greater)
      condition = 15
    case default
      condition = 13
    end select
    if (type == t_u64 .and. condition >= 12) then    ! the instructions for numbers without sign
      condition = condition - 8
      if (condition == 4) condition = 2
      if (condition == 5) condition = 3
    end if
    if (jump_follows) return
    call put_text(a2_text, '0f ')                    ! setcc al. movzx x, al
    call put_hexadecimal(a2_text, int(144 + condition, int64), 2)
    call line(' c0')
    call bytes('4c 0f b6', x, 0)
    condition = 0
  end subroutine compare

  subroutine compare_number(r, n)
    integer, intent(in) :: r
    integer(int64), intent(in) :: n
    integer :: i
    call bytes('49 81', 7, r)
    do i = 1, 4
      call put_hexadecimal(a2_text, ishft(n, 8 - 8*i), 2)
      call put_byte_to(a2_text, 32)
    end do
    call put_byte_to(a2_text, 10)
  end subroutine compare_number

  ! Jumps to a label if the comparison just made, or else the value in register r, is true or false
  subroutine jump_if(wanted, r, label)
    logical, intent(in) :: wanted
    integer, intent(in) :: r, label
    if (condition /= 0) then
      if (.not. wanted) condition = ieor(condition, 1)
      call put_text(a2_text, '0f ')
      call put_hexadecimal(a2_text, int(128 + condition, int64), 2)
      call put_label(' >', label)
      condition = 0
    else
      if (wanted) call put_text(a2_text, 'jump_is_not')
      if (.not. wanted) call put_text(a2_text, 'jump_is')
      call put_register(r)
      call put_label(' 0 ', label)
    end if
  end subroutine jump_if

  subroutine end_of_part(b)                          ! a result stands in its register, everything below on the stack
    integer, intent(in) :: b
    if (depth > block_depth(b)) call use_values(1)
    depth = block_depth(b)
  end subroutine end_of_part

  subroutine branch(code, b)
    integer, intent(in) :: code, b
    integer :: label, over
    label = block_end(b)
    if (block_code(b) == o_loop) then
      label = block_start(b)
      call refill_head(b)
    end if
    if (code == o_branch) then
      call drop_stack(pushed - min(pushed, block_depth(b)))
      call put_label('jump ', label)
      call invalidate_slots()
      return
    end if
    if (condition == 0) call use_values(1)
    depth = depth - 1
    if (pushed > block_depth(b)) then
      labels = labels + 1
      over = labels
      call jump_if(.false., register_of(depth + 1), over)
      call drop_stack(pushed - block_depth(b))
      call put_label('jump ', label)
      call put_label(':', over)
    else
      call jump_if(.true., register_of(depth + 1), label)
    end if
  end subroutine branch

  recursive subroutine search_case(list, first, last, r, none)    ! the cases stand in the order of their numbers
    type(code_list), intent(in) :: list
    integer, intent(in) :: first, last, r, none
    integer :: i, middle, lower
    if (last - first < 4) then
      do i = first, last
        call compare_case(list%op(i)%n, r)
        call put_label('0f 84 >l', label_base + list%op(i)%a)
      end do
      call put_label('jump ', none)
    else
      middle = (first + last)/2
      labels = labels + 1
      lower = labels
      call compare_case(list%op(middle)%n, r)
      call put_label('0f 8c >', lower)
      call search_case(list, middle, last, r, none)
      call put_label(':', lower)
      call search_case(list, first, middle - 1, r, none)
    end if
  end subroutine search_case

  subroutine compare_case(n, r)
    integer(int64), intent(in) :: n
    integer, intent(in) :: r
    if (is_small(n)) then
      call compare_number(r, n)
    else
      call set_register(mod(r + 1, window), n)
      call bytes('4d 39', mod(r + 1, window), r)
    end if
  end subroutine compare_case

  subroutine convert(from, to)
    integer, intent(in) :: from, to
    integer :: r, over
    if (from == to) return
    call need_values(1)
    if (.not. (type_is_real(from) .or. type_is_real(to))) then
      if (type_bytes(to) == 8) return
      if (type_bytes(from) < type_bytes(to) .and. (type_is_signed(to) .or. .not. type_is_signed(from))) return
      call drop_value_slot(depth)
      call to_register(depth)
      call wrap(to, register_of(depth))
      return
    end if
    call drop_value_slot(depth)
    call to_register(depth)
    r = register_of(depth)
    if (type_is_real(from) .and. type_is_real(to)) then
      call bytes('66 49 0f 6e', 0, r)
      call real_instruction(from, '0f 5a c0')
      call bytes('66 49 0f 7e', 0, r)
    else if (type_is_real(to)) then
      over = 0
      if (from == t_u64) then                        ! halves of numbers from 2**63, rounded to odd
        labels = labels + 2
        over = labels
        call bytes('4d 85', r, r)                    ! test r, r. jns
        call put_label('0f 89 >', over - 1)
        call bytes('4c 89', r, 0)                    ! mov rax, r. and eax, 1. shr r, 1. or r, rax
        call line('83 e0 01')
        call bytes('49 d1', 5, r)
        call bytes('49 09', 0, r)
        call from_integer(to, r)
        call real_instruction(to, '0f 58 c0')
        call put_label('jump ', over)
        call put_label(':', over - 1)
      end if
      call from_integer(to, r)
      if (over /= 0) call put_label(':', over)
      call bytes('66 49 0f 7e', 0, r)
    else
      call bytes('66 49 0f 6e', 0, r)
      if (to == t_u64) then
        labels = labels + 1
        over = labels
        call to_integer(from, r)
        call bytes('4d 85', r, r)                    ! the result is negative if the number was too large
        call put_label('0f 89 >', over)
        call line('48 b8 00 00 00 00 00 00 e0 43')   ! mov rax, 2.0**63
        call line('66 48 0f 6e c8')                  ! movq xmm1, rax
        if (from == t_f32) call line('f2 0f 5a c9')
        call real_instruction(from, '0f 5c c1')
        call to_integer(from, r)
        call bytes('49 0f ba', 7, r)                 ! btc r, 63
        call line('3f')
        call put_label(':', over)
      else
        call to_integer(from, r)
        call wrap(to, r)
      end if
    end if
  end subroutine convert

  subroutine from_integer(type, r)                   ! cvtsi2sd xmm0, r
    integer, intent(in) :: type, r
    if (type == t_f32) call bytes('f3 49 0f 2a', 0, r)
    if (type /= t_f32) call bytes('f2 49 0f 2a', 0, r)
  end subroutine from_integer

  subroutine to_integer(type, r)                     ! cvttsd2si r, xmm0
    integer, intent(in) :: type, r
    if (type == t_f32) call bytes('f3 4c 0f 2c', r, 0)
    if (type /= t_f32) call bytes('f2 4c 0f 2c', r, 0)
  end subroutine to_integer

end module a2_output
